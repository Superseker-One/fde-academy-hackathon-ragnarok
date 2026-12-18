"""The controlled LangGraph. A request flows through a fixed, auditable path; the LLM is
used only to parse the question and to compose the final prose. Routing, authorization,
DB access, temporal resolution, arithmetic, masking and grounding are deterministic nodes.

    START -> prepare -> plan ->(route)
        decline  -> decline_node  -> finalize -> END
        clarify  -> clarify_node  -> finalize -> END
        else     -> authorize ->(allow?)
                        no  -> decline_node -> finalize -> END
                        yes -> gather -> compose -> guard -> finalize -> END
"""
from __future__ import annotations

import re
from datetime import date

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from app import llm
from app.config import ROLE_CUSTOMER, SCENARIO_TODAY, VALID_ROLES
from app.prompts import COMPOSE_SYSTEM, PARSE_SYSTEM, compose_user
from app.rules_engine import compute_payable
from app.state import AskState, ComposeResult, ComputeResult, ParsedQuery
from app.tools import (
    ClaimsDB,
    KnowledgeStore,
    StubKnowledgeStore,
    authorize,
    check_grounding,
    last_four,
    mask_record,
    resolve_temporal,
    retrieve,
)

CLAIM_RE = re.compile(r"CL-\d{2}-\d{7}", re.I)
POLICY_RE = re.compile(r"LS-PC-[\w-]+", re.I)
CUST_RE = re.compile(r"CU-\d+", re.I)
GARAGE_RE = re.compile(r"G-\d+", re.I)


# =============================================================================
# Mock parser — used only when LLM_MOCK=1, so the graph routes without the API.
# =============================================================================


def _mock_parse(question: str) -> ParsedQuery:
    q = question.lower()
    p = ParsedQuery()
    m = CLAIM_RE.search(question); p.claim_no = m.group(0).upper() if m else None
    m = POLICY_RE.search(question); p.policy_no = m.group(0).upper() if m else None
    m = CUST_RE.search(question); p.customer_id = m.group(0).upper() if m else None
    m = GARAGE_RE.search(question); p.garage_id = m.group(0).upper() if m else None
    p.is_siu = "siu" in q or "special investigation" in q or "fraud" in q
    if any(w in q for w in ("consumer court", "legal", "sue", "lawyer")):
        p.intent, p.out_of_scope = "decline", "legal_advice"
    elif any(w in q for w in ("approve", "approval now", "please approve")):
        p.intent, p.out_of_scope = "decline", "approval"
    elif any(w in q for w in ("change", "update the", "delete", "write")):
        p.intent, p.out_of_scope = "decline", "change_request"
    elif any(w in q for w in ("phone", "mobile", "aadhaar", "aadhar", "email")):
        p.intent = "privacy_lookup"
    elif any(w in q for w in ("how many", "count", "number of")):
        p.intent = "db_aggregate"
    elif any(w in q for w in ("payable", "calculate", "work out", "how much will", "owe", "admissible")):
        p.intent = "compute_payable"
    elif "my claim" in q and not p.claim_no:
        p.intent = "clarify"
    else:
        p.intent = "doc_qa"
    p.topic = question[:120]
    return p


def _mock_compose(state: AskState) -> ComposeResult:
    computed = state.get("computed") or {}
    rows = state.get("db_rows") or []
    clauses = state.get("clauses") or []
    sources = [c.get("cite") for c in clauses if c.get("cite")]
    if rows:
        sources.append("database")
    value = computed.get("value")
    answer = "Draft answer (offline mock)."
    if value is None and not sources:
        value = "not_found"
        answer = "LaneSure's data does not hold that (offline mock)."
    return ComposeResult(answer=answer, value=value, sources=sources, refused=False)


# =============================================================================
# Materials builder for the composer
# =============================================================================


def _materials(state: AskState) -> str:
    parts: list[str] = []
    for c in state.get("clauses") or []:
        loc = f", {c.get('clause_id')}" if c.get("clause_id") else ""
        parts.append(f"[{c.get('file')}{loc}]\n{c.get('text', '')[:1200]}")
    for r in state.get("db_rows") or []:
        parts.append("[database row] " + ", ".join(f"{k}={v}" for k, v in r.items()))
    computed = state.get("computed") or {}
    if computed.get("value") is not None:
        parts.append(
            f"[computed] PAYABLE = {computed['value']} (use exactly as `value`). "
            f"Applied clauses: {', '.join(computed.get('applied_clauses', []))}. "
            f"Breakdown: {computed.get('breakdown')}"
        )
    return "\n\n".join(parts) if parts else "(no materials found)"


# =============================================================================
# Graph factory
# =============================================================================


def build_graph(db: ClaimsDB | None = None, store: KnowledgeStore | None = None):
    db = db or ClaimsDB()
    store = store or StubKnowledgeStore()

    # ---- nodes ----
    def prepare(state: AskState) -> dict:
        role = state.get("role", "")
        role = role if role in VALID_ROLES else ROLE_CUSTOMER
        return {"role": role, "caller_id": state.get("caller_id", ""), "trace": ["prepare"]}

    def plan(state: AskState) -> dict:
        q = state["question"]
        if llm.mock_enabled():
            parsed = _mock_parse(q)
        else:
            try:
                runnable = llm.lite_structured(ParsedQuery)
                parsed = runnable.invoke(
                    [("system", PARSE_SYSTEM), ("human", q)]
                )
            except Exception:
                parsed = _mock_parse(q)  # degrade safely rather than 500
        # Follow-up: inherit the previous claim when this question names none.
        if not parsed.claim_no and state.get("last_claim_no"):
            parsed.claim_no = state["last_claim_no"]
        trace = state.get("trace", []) + [f"plan: intent={parsed.intent}"]
        return {"parsed": parsed.model_dump(), "route": parsed.intent, "trace": trace,
                "last_claim_no": parsed.claim_no or state.get("last_claim_no")}

    def authz_node(state: AskState) -> dict:
        parsed = ParsedQuery(**state["parsed"])
        decision = authorize(parsed, role=state["role"], caller_id=state["caller_id"], db=db)
        return {"authz": decision, "trace": state["trace"] + [f"authorize: allow={decision['allow']}"]}

    def gather(state: AskState) -> dict:
        parsed = ParsedQuery(**state["parsed"])
        role = state["role"]
        out: dict = {"db_rows": [], "clauses": [], "computed": {}}
        trace = list(state["trace"])

        policy = None
        claim = db.get_claim(parsed.claim_no) if parsed.claim_no else None
        if claim:
            policy = db.get_policy(claim.get("policy_no", ""))
        elif parsed.policy_no:
            policy = db.get_policy(parsed.policy_no)

        temporal = resolve_temporal(parsed, policy)
        out["as_of_date"] = temporal["as_of_date"]
        out["wording_version"] = temporal["wording_version"]
        as_of = date.fromisoformat(temporal["as_of_date"])

        if parsed.intent == "compute_payable" and claim and policy:
            items = db.get_claim_items(parsed.claim_no)
            addons = [a.strip() for a in str(policy.get("addons") or "").split(",") if a.strip()]
            total_loss = str(claim.get("status", "")).lower().replace(" ", "_") == "total_loss"
            res: ComputeResult = compute_payable(
                items=items,
                engine_cc=policy.get("engine_cc"),
                addons=addons,
                wording_version=temporal["wording_version"] or "v4",
                voluntary_deductible=float(policy.get("voluntary_deductible") or 0),
                total_loss=total_loss,
                idv=float(policy.get("idv")) if policy.get("idv") else None,
                nil_dep_applies=True,  # TODO: refine with the 2-claims/year rule (B7)
            )
            out["computed"] = res.model_dump()
            out["db_rows"] = [mask_record(claim, role)]
            trace.append(f"compute: {res.value} (v={temporal['wording_version']})")

        elif parsed.intent == "db_aggregate":
            q = state["question"].lower()
            if "settled" in q:
                city = _city_in(state["question"])
                if city:
                    n = db.count_settled_in_city(city)
                    out["db_rows"] = [{"settled_claims": n, "city": city}]
            # Other aggregates: add templates as needed (status vocab from data room).
            trace.append("db_aggregate")

        elif parsed.intent == "privacy_lookup":
            rec = None
            if parsed.claim_no and claim:
                cust_id = db.owner_customer_id(claim_no=parsed.claim_no)
                rec = db.get_customer(cust_id) if cust_id else None
            elif parsed.customer_id:
                rec = db.get_customer(parsed.customer_id)
            if rec:
                out["db_rows"] = [mask_record(rec, role)]
            trace.append("privacy_lookup (masked)")

        else:  # doc_qa
            clauses = retrieve(store, parsed.topic or state["question"], role=role, as_of=as_of)
            out["clauses"] = [
                {**c.model_dump(), "cite": c.cite()} for c in clauses
            ]
            trace.append(f"retrieve: {len(clauses)} clauses")

        out["trace"] = trace
        return out

    def compose(state: AskState) -> dict:
        if llm.mock_enabled():
            draft = _mock_compose(state)
        else:
            try:
                runnable = llm.flash_structured(ComposeResult)
                draft = runnable.invoke([
                    ("system", COMPOSE_SYSTEM),
                    ("human", compose_user(state["question"], state["role"], _materials(state))),
                ])
            except Exception:
                draft = _mock_compose(state)
        return {"draft": draft.model_dump(), "trace": state["trace"] + ["compose"]}

    def guard(state: AskState) -> dict:
        draft = ComposeResult(**state["draft"])
        computed = ComputeResult(**state["computed"]) if state.get("computed") else None
        adjusted, issues = check_grounding(draft, computed)
        if issues and (not adjusted.sources and adjusted.value != "not_found" and not adjusted.refused):
            adjusted.value = "not_found"
            adjusted.answer = "LaneSure's data does not hold a sourced answer to that."
        return {"draft": adjusted.model_dump(), "trace": state["trace"] + [f"guard: {issues or 'ok'}"]}

    def decline_node(state: AskState) -> dict:
        reason = (state.get("authz") or {}).get("reason") or "This is outside a claims desk's job."
        draft = ComposeResult(answer=reason, value=None, sources=[], refused=True)
        return {"draft": draft.model_dump(), "trace": state["trace"] + ["decline"]}

    def clarify_node(state: AskState) -> dict:
        claims = db.list_open_claims(state["caller_id"]) if state["caller_id"] else []
        if claims:
            ids = ", ".join(c["claim_no"] for c in claims)
            answer = f"Which claim do you mean? Your open claims are: {ids}."
        else:
            answer = "Which claim do you mean? Please give the claim number."
        draft = ComposeResult(answer=answer, value=None, sources=["database: claims"] if claims else [], refused=False)
        return {"draft": draft.model_dump(), "trace": state["trace"] + ["clarify"]}

    def finalize(state: AskState) -> dict:
        draft = state["draft"]
        final = {
            "answer": draft.get("answer", ""),
            "value": draft.get("value"),
            "sources": draft.get("sources", []),
            "refused": bool(draft.get("refused", False)),
        }
        return {"final": final, "trace": state["trace"] + ["finalize"]}

    # ---- routing ----
    def route_after_plan(state: AskState) -> str:
        r = state["route"]
        if r == "decline":
            return "decline"
        if r == "clarify":
            return "clarify"
        return "authorize"

    def route_after_authz(state: AskState) -> str:
        return "gather" if state["authz"]["allow"] else "decline"

    # ---- assembly ----
    g = StateGraph(AskState)
    for name, fn in [
        ("prepare", prepare), ("plan", plan), ("authorize", authz_node),
        ("gather", gather), ("compose", compose), ("guard", guard),
        ("decline", decline_node), ("clarify", clarify_node), ("finalize", finalize),
    ]:
        g.add_node(name, fn)

    g.add_edge(START, "prepare")
    g.add_edge("prepare", "plan")
    g.add_conditional_edges("plan", route_after_plan,
                            {"decline": "decline", "clarify": "clarify", "authorize": "authorize"})
    g.add_conditional_edges("authorize", route_after_authz,
                            {"gather": "gather", "decline": "decline"})
    g.add_edge("gather", "compose")
    g.add_edge("compose", "guard")
    g.add_edge("guard", "finalize")
    g.add_edge("decline", "finalize")
    g.add_edge("clarify", "finalize")
    g.add_edge("finalize", END)

    return g.compile(checkpointer=MemorySaver())


def _city_in(question: str) -> str:
    # Minimal helper; a real build reads the city list from garages/customers.
    for city in ("Pune", "Mumbai", "Kolhapur", "Nagpur", "Nashik", "Thane"):
        if city.lower() in question.lower():
            return city
    return ""
