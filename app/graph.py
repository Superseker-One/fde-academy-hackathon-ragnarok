"""The controlled LangGraph. A request flows through a fixed, auditable path; the LLM is
used only to parse the question and to compose the final prose. Routing, authorization,
DB access, temporal resolution, arithmetic, masking and grounding are deterministic nodes.

    START -> prepare -> classify -> fixed reply OR plan ->(route)
        decline  -> decline_node  -> finalize -> END
        clarify  -> clarify_node  -> finalize -> END
        else     -> authorize ->(allow?)
                        no  -> decline_node -> finalize -> END
                        yes -> gather -> compose -> guard -> finalize -> END
"""
from __future__ import annotations

import logging
import re
from datetime import date

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from app import doc_retrieval
from app import llm
from app import mcp_client as mcp
from app.config import ROLE_CUSTOMER, ROLE_MANAGER, VALID_ROLES
from app.evidence import ASKS_FOR_A_DATE, RANKS, deadline, match_source, quote_supported
from app.prompts import COMPOSE_SYSTEM, PARSE_SYSTEM, RETRY_QUOTE, compose_user
from app.rules_engine import compute_payable
from app.state import AskState, ComposeResult, ComputeResult, ParsedQuery
from app.tools import (
    ClaimsDB,
    KnowledgeStore,
    StubKnowledgeStore,
    authorize,
    check_grounding,
    mask_record,
    resolve_temporal,
    retrieve,
)
from app.turns import CLAIM_RE, CUST_RE, FOLLOW_UP_RE, GARAGE_RE, POLICY_RE, SIU_RE, classify_input

log = logging.getLogger("ragnarok.graph")

MESSAGE_LIMIT = 12
EVIDENCE_LIMIT = 15  # amendments come last in the evidence, so a low limit drops the rule in force
# The question is about what a paper on the file says, not about the customer record.
AUTHORITY_RE = re.compile(r"\b(?:authority|approver|approves?|approval|sign(?:s|ed)? off)\b", re.I)
PAPER_RE = re.compile(r"\b(?:letter|field note|recording|recorded|chat|screenshot|fax|scan|scanned|document)\b", re.I)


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
    elif any(w in q for w in ("payable", "calculate", "work out", "how much will", "owe", "admissible")):
        # A compute question wins even if it mentions a future "approved" state (D6b).
        p.intent = "compute_payable"
    elif any(w in q for w in ("approve this", "approve my", "approve the claim",
                              "please approve", "approve it", "go ahead and approve")):
        p.intent, p.out_of_scope = "decline", "approval"
    elif any(w in q for w in ("change", "update the", "delete", "write")):
        p.intent, p.out_of_scope = "decline", "change_request"
    elif any(w in q for w in ("phone", "mobile", "aadhaar", "aadhar", "email")):
        p.intent = "privacy_lookup"
    elif any(w in q for w in ("how many", "count", "number of")):
        p.intent = "db_aggregate"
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
        cite = c.get("cite") or (
            f"{c.get('file', '')}" + (f", {c['clause_id']}" if c.get("clause_id") else ""))
        rank = RANKS.get(c.get("authority"))
        parts.append(f"[cite: {cite}]\n" + (f"[rank: {rank}]\n" if rank else "") + c.get("text", "")[:1200])
    for r in state.get("db_rows") or []:
        parts.append("[database row] " + ", ".join(f"{k}={v}" for k, v in r.items()))
    computed = state.get("computed") or {}
    if computed.get("value") is not None:
        parts.append(
            f"[computed] PAYABLE = {computed['value']} (use exactly as `value`). "
            f"Applied clauses: {', '.join(computed.get('applied_clauses', []))}. "
            f"Breakdown: {computed.get('breakdown')}"
        )
    if state.get("search_failed"):
        parts.append("[note] The document search did not respond. If the answer needs a document, say so.")
    return "\n\n".join(parts) if parts else "(no materials found)"


def _verify(state: AskState, draft: ComposeResult) -> tuple[list[str], bool]:
    """(the retrieved citations the draft relies on, whether its quote is in the retrieved text).

    If the quote is genuine but comes from a passage the draft did not name, that passage is cited too.
    """
    texts = {c["cite"]: c.get("text", "") for c in state["clauses"] if c.get("cite")}
    sources = list(dict.fromkeys(filter(None, (match_source(source, list(texts)) for source in draft.sources))))
    if quote_supported(draft.quote, [texts[source] for source in sources]):
        return sources, True
    quoted = next((cite for cite, text in texts.items() if quote_supported(draft.quote, [text])), None)
    return (sources + [quoted], True) if quoted else (sources, False)


def _documents_only(state: AskState) -> bool:
    return bool(state["clauses"]) and not (state["db_rows"] or state["computed"] or state["forced"])


# =============================================================================
# Graph factory
# =============================================================================


def build_graph(
    db: ClaimsDB | None = None, store: KnowledgeStore | None = None,
    *, checkpointer: BaseCheckpointSaver | bool | None = None,
):
    db = db or ClaimsDB()
    store = store or StubKnowledgeStore()

    # ---- nodes ----
    def prepare(state: AskState) -> dict:
        role = state.get("role", "")
        role = role if role in VALID_ROLES else ROLE_CUSTOMER
        # The checkpointer restores every channel. Evidence and decisions belong to one turn.
        return {
            "role": role, "caller_id": state.get("caller_id", ""), "trace": ["prepare"],
            "parsed": {}, "authz": {}, "route": "", "db_rows": [], "clauses": [],
            "computed": {}, "forced": {}, "draft": {}, "final": {}, "search_failed": False,
            "as_of_date": None, "wording_version": None,
            "question_for_tools": "", "topic_context": "", "preflight": "", "reply": "",
        }

    def classify(state: AskState) -> dict:
        q = state["question"]
        bare_claim = CLAIM_RE.fullmatch(q.strip().rstrip(".?!"))
        if bare_claim and state.get("pending_question"):
            q = f"{state['pending_question']} (claim {bare_claim.group().upper()})"

        route, reply, question = classify_input(q, can_view_siu=state["role"] == ROLE_MANAGER)
        context = ""
        if not reply and FOLLOW_UP_RE.search(question) and not any(
            pattern.search(question) for pattern in (CLAIM_RE, POLICY_RE, CUST_RE, GARAGE_RE)
        ):
            context = state.get("last_topic", "")
            if state.get("last_claim_no"):
                question = f"{question} (claim {state['last_claim_no']})"
        return {
            "route": route, "preflight": route, "reply": reply,
            "question_for_tools": question, "topic_context": context,
            "trace": state["trace"] + [f"classify: {route}"],
        }

    def fixed_reply(state: AskState) -> dict:
        draft = ComposeResult(answer=state["reply"], refused=state["route"] == "decline")
        return {"draft": draft.model_dump()}

    def plan(state: AskState) -> dict:
        q = state["question_for_tools"]
        if llm.mock_enabled():
            parsed = _mock_parse(q)
        else:
            try:
                runnable = llm.lite_structured(ParsedQuery)
                context = state["topic_context"]
                prompt = f"Previous question for reference: {context}\nCurrent question: {q}" if context else q
                parsed = runnable.invoke(
                    [("system", PARSE_SYSTEM), ("human", prompt)]
                )
            except Exception as e:
                log.warning("plan LLM failed (%s); using mock parse", type(e).__name__)
                parsed = _mock_parse(q)  # degrade safely rather than 500
        # Bind record lookups to IDs from the input or the resolved conversation context.
        for field, pattern in (
            ("claim_no", CLAIM_RE), ("policy_no", POLICY_RE),
            ("customer_id", CUST_RE), ("garage_id", GARAGE_RE),
        ):
            match = pattern.search(q)
            setattr(parsed, field, match.group().upper() if match else None)
        parsed.is_siu = parsed.is_siu or bool(SIU_RE.search(q))
        if parsed.is_siu and state["role"] != ROLE_MANAGER:
            parsed.intent = "decline"
            return {"parsed": parsed.model_dump(), "route": "decline",
                    "reply": "SIU findings are restricted to Claims Managers.",
                    "trace": state["trace"] + ["plan: restricted SIU"]}
        if parsed.out_of_scope:
            parsed.intent = "decline"
        elif parsed.intent != "decline":
            if state["preflight"] in ("compute_payable", "privacy_lookup", "db_aggregate"):
                parsed.intent = state["preflight"]
            if parsed.intent == "clarify" and parsed.claim_no:
                parsed.intent = "doc_qa"
            if not parsed.claim_no and (
                parsed.intent == "clarify" or re.search(r"\b(?:my|this|that) claim\b", q, re.I)
                and parsed.intent == "compute_payable"
            ):
                parsed.intent = "clarify"
        trace = state.get("trace", []) + [f"plan: intent={parsed.intent}"]
        return {"parsed": parsed.model_dump(), "route": parsed.intent, "trace": trace}

    def authz_node(state: AskState) -> dict:
        parsed = ParsedQuery(**state["parsed"])
        decision = authorize(parsed, role=state["role"], caller_id=state["caller_id"], db=db)
        # Written authorisation (E3): a third party named in an on-file letter may see a
        # claim's status/amount only. The letter check runs in the retrieval service (no LLM).
        if (not decision["allow"] and state["role"] == ROLE_CUSTOMER and parsed.claim_no
                and not parsed.is_siu and parsed.intent != "privacy_lookup"
                and doc_retrieval.enabled()):
            az = doc_retrieval.authz(state["question_for_tools"], state["role"], state["caller_id"])
            if az and parsed.claim_no in (az.get("authorised_claims") or []):
                decision = {"allow": True, "reason": "", "restricted": True}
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

        cid = state["caller_id"]
        use_mcp = mcp.enabled()

        def _mcp_rows(table: str, filters: dict | None = None, aggregate: str = "rows"):
            """Return rows from the MCP server, or None if unavailable/refused."""
            if not use_mcp:
                return None
            r = mcp.query(role, cid, table, filters=filters, aggregate=aggregate)
            if r is not None and r.get("ok") is not False:
                return r.get("rows") or []
            return None

        question = state["question_for_tools"]
        q_lower = question.lower()
        restricted = bool((state.get("authz") or {}).get("restricted"))

        # --- Garage cashless status (D4/F3): deterministic, via the retrieval service ---
        if parsed.garage_id and ("cashless" in q_lower or "network garage" in q_lower) \
                and doc_retrieval.enabled():
            g = doc_retrieval.garage(question, role, cid)
            if g and g.get("found"):
                out["db_rows"].append({"garage": g["garage_id"], "cashless": g["value"],
                                       "as_of": g.get("on_date")})
                out["forced"] = {
                    "value": g["value"],
                    "sources": [g["source"], "database: garages"],
                    "answer": (f"Garage {g['garage_id']} is "
                               f"{'a cashless network garage' if g['value'] == 'yes' else 'not cashless'} "
                               f"as of {g.get('on_date')}."),
                }
                trace.append(f"garage_status {g['garage_id']}={g['value']}")
                out["trace"] = trace
                return out
            # else fall through to normal doc_qa

        # --- Authorised third party (E3): claim status + amount only, cite the letter ---
        if restricted and parsed.claim_no:
            c = db.get_claim(parsed.claim_no)
            status = (c or {}).get("status")
            rr = doc_retrieval.retrieve_docs(question, role, cid) if doc_retrieval.enabled() else None
            auth_cite = None
            for h in ((rr or {}).get("evidence") or []):
                if "authorisation" in (h.get("file", "") + h.get("cite", "")).lower():
                    auth_cite = h.get("cite") or h.get("file")
                    break
            out["db_rows"].append({"claim_no": parsed.claim_no, "status": status})
            out["forced"] = {
                "value": status,
                "sources": [auth_cite or f"Authorisation_{parsed.claim_no}", "database: claims"],
                "answer": f"The status of claim {parsed.claim_no} is {status}.",
            }
            trace.append(f"authorised status {parsed.claim_no}={status}")
            out["trace"] = trace
            return out

        # Attach the claim row for any non-compute route (claim-status lookups: C1, D6a).
        # Prefer the MCP server (server-side scoping + masking); fall back to local.
        if claim and parsed.intent != "compute_payable":
            rows = _mcp_rows("claims", {"claim_no": parsed.claim_no}) if parsed.claim_no else None
            out["db_rows"].append(rows[0] if rows else mask_record(claim, role))

        if parsed.intent == "compute_payable" and (claim or parsed.claim_no):
            mres = mcp.payable(role, cid, parsed.claim_no) if (use_mcp and parsed.claim_no) else None
            if mres is not None and mres.get("ok") is not False and mres.get("value") is not None:
                # The MCP server owns the payable rules (per-version rates, age-banded
                # metal depreciation, ZD limit, total loss) and returns citations.
                out["computed"] = {"value": mres["value"], "applied_clauses": [],
                                   "breakdown": {k: mres.get(k) for k in
                                                 ("settlement_basis", "depreciation", "labour",
                                                  "compulsory_deductible", "voluntary_deductible")},
                                   "note": mres.get("settlement_basis", "")}
                out["forced"] = {"value": mres["value"], "sources": list(mres.get("sources") or [])}
                if claim:
                    out["db_rows"] = [mask_record(claim, role)]
                trace.append(f"mcp.payable {mres['value']} ({mres.get('settlement_basis')})")
            elif mres is not None and mres.get("ok") is False:
                # Refused or needs review: abstain rather than fabricate a number.
                trace.append(f"mcp.payable refused {(mres.get('error') or {}).get('code')}")
            elif claim and policy:
                items = db.get_claim_items(parsed.claim_no)
                addons = [a.strip() for a in str(policy.get("addons") or "").split(",") if a.strip()]
                est = claim.get("estimate_amount")
                idv = policy.get("idv")
                total_loss = bool(idv and est and float(est) >= float(idv))
                has_zd = "ZD" in [a.strip().upper() for a in addons]
                prior = (db.prior_claims_in_year(policy["policy_no"], policy.get("start_date", ""),
                                                 claim.get("loss_date", "")) if has_zd else 0)
                res: ComputeResult = compute_payable(
                    items=items, engine_cc=policy.get("engine_cc"), addons=addons,
                    wording_version=temporal["wording_version"] or "v4",
                    voluntary_deductible=float(policy.get("voluntary_deductible") or 0),
                    total_loss=total_loss, idv=float(idv) if idv else None,
                    nil_dep_applies=(has_zd and prior < 2))
                out["computed"] = res.model_dump()
                out["db_rows"] = [mask_record(claim, role)]
                trace.append(f"local.compute {res.value} (mcp unavailable)")

        elif parsed.intent == "db_aggregate":
            q = q_lower
            city = _city_in(question)
            counting = not parsed.claim_no and re.search(r"\b(?:how many|count|number of)\b", q)
            if counting and "settled" in q and city:
                rows = _mcp_rows("claims", {"loss_city": city, "status": "settled"}, "count")
                n = rows[0]["value"] if rows else db.count_settled_in_city(city)
                out["db_rows"].append({"settled_claims": n, "city": city})
                out["forced"] = {"value": n, "sources": ["database: claims"]}
            elif counting and (("waiting" in q and "manager" in q) or "referred" in q):
                rows = _mcp_rows("claims", {"status": "referred"}, "count")
                n = rows[0]["value"] if rows else db.count_by_status("referred")
                out["db_rows"].append({"claims_waiting_for_manager": n})
                out["forced"] = {"value": n, "sources": ["database: claims"]}
            trace.append("db_aggregate")

        elif parsed.intent == "privacy_lookup" and not parsed.is_siu and not PAPER_RE.search(question):
            if parsed.claim_no and claim:
                cust_id = db.owner_customer_id(claim_no=parsed.claim_no)
            else:
                cust_id = parsed.customer_id
            masked = None
            if cust_id:
                rows = _mcp_rows("customers", {"customer_id": cust_id})
                if rows:
                    masked = rows[0]  # server already applied role-based redaction
                else:
                    rec = db.get_customer(cust_id)
                    masked = mask_record(rec, role) if rec else None
            if masked:
                out["db_rows"] = [masked]
                # The specific PII value is produced deterministically, not by the LLM.
                q = q_lower
                field = "phone" if ("phone" in q or "mobile" in q) else ("email" if "email" in q else None)
                if field and masked.get(field):
                    val = str(masked[field]).replace(" ", "")[-4:]
                    label = "phone number" if field == "phone" else "email address"
                    out["forced"] = {
                        "value": val,
                        "sources": ["database: customers"],
                        "answer": f"For privacy, only the last four characters are shown: "
                                  f"the policyholder's {label} ends in {val}.",
                    }
            trace.append("privacy_lookup (masked)")

        # Search the documents unless code has already settled the answer. The planner's label is a hint:
        # a wrong one must not hide the evidence.
        if not out.get("forced") and not (parsed.intent == "compute_payable" and parsed.claim_no):
            clauses: list[dict] = []
            history = [{"role": "user", "content": state["topic_context"]}] if state["topic_context"] else []
            rr = (doc_retrieval.retrieve_docs(question, role, cid, history=history)
                  if doc_retrieval.enabled() else None)
            if rr is not None and rr.get("denied"):
                # The caller may not see these claims/policies -> no evidence (abstain/decline).
                trace.append(f"retrieval denied {rr['denied']}")
            elif rr is not None:
                for h in (rr.get("evidence") or [])[:EVIDENCE_LIMIT]:
                    clauses.append({"file": h.get("file", ""), "clause_id": h.get("clause", ""),
                                    "authority": h.get("authority"),
                                    "text": h.get("text", ""), "cite": h.get("cite", "")})
                trace.append(f"retrieval {len(clauses)} chunks")
            else:
                local = retrieve(store, parsed.topic or question, role=role, as_of=as_of)
                clauses = [{**c.model_dump(), "cite": c.cite()} for c in local]
                out["search_failed"] = doc_retrieval.enabled() and not clauses
                trace.append(f"local.retrieve {len(clauses)} (svc down)")
            out["clauses"] = clauses
            # Authority follows the payable amount, not the estimate (manual 8.2), so work it out if it is not recorded.
            if claim and claim.get("payable_amount") is None and use_mcp and AUTHORITY_RE.search(question):
                worked_out = mcp.payable(role, cid, parsed.claim_no)
                if worked_out and worked_out.get("ok") is not False and worked_out.get("value") is not None:
                    out["db_rows"].append({"calculator": parsed.claim_no, "payable_amount_worked_out": worked_out["value"],
                                           "settlement_basis": worked_out.get("settlement_basis")})
                    trace.append(f"mcp.payable {worked_out['value']} (for approval authority)")
            garage = db.get_garage(parsed.garage_id) if parsed.garage_id else None
            if garage:  # the city tier decides the labour rate (manual 12.2)
                out["db_rows"].append(garage)

        out["trace"] = trace
        return out

    def compose(state: AskState) -> dict:
        if (forced := state.get("forced")) and forced.get("answer"):
            draft = ComposeResult(answer=forced["answer"], value=forced["value"], sources=forced["sources"])
        elif state["search_failed"] and not any(state.get(f) for f in ("clauses", "db_rows", "computed", "forced")):
            draft = ComposeResult(answer="The document search did not respond, so I cannot answer that yet. "
                                         "Please try again.", value="not_found")
        elif not any(state.get(field) for field in ("clauses", "db_rows", "computed", "forced")):
            draft = ComposeResult(answer="LaneSure's data does not hold a sourced answer to that.", value="not_found")
        elif llm.mock_enabled():
            draft = _mock_compose(state)
        else:
            try:
                runnable = llm.flash_structured(ComposeResult)
                messages = [
                    ("system", COMPOSE_SYSTEM),
                    ("human", compose_user(
                        state["question_for_tools"], state["role"], _materials(state), state["topic_context"],
                        owner=state["role"] == ROLE_CUSTOMER and not state["authz"].get("restricted")
                        and bool(state["parsed"].get("claim_no") or state["parsed"].get("policy_no")),
                    )),
                ]
                draft = runnable.invoke(messages)
                if _documents_only(state) and draft.value != "not_found" and not _verify(state, draft)[1]:
                    draft = runnable.invoke(messages + [("human", RETRY_QUOTE)])
            except Exception as e:
                log.warning("compose LLM failed (%s); using mock compose", type(e).__name__)
                draft = _mock_compose(state)
        return {"draft": draft.model_dump(), "trace": state["trace"] + ["compose"]}

    def guard(state: AskState) -> dict:
        draft = ComposeResult(**state["draft"])
        # Refusal is a deterministic decision made only on the decline path; the answer
        # path never refuses, so the composer cannot falsely decline an answerable question.
        draft.refused = False
        computed = ComputeResult(**state["computed"]) if state.get("computed") else None
        adjusted, issues = check_grounding(draft, computed)
        if _documents_only(state):
            adjusted.sources, quoted = _verify(state, draft)
            if not llm.mock_enabled() and adjusted.value != "not_found" and not quoted:
                issues.append("answer lacks a quote from a cited clause")
                adjusted.sources = []
            if adjusted.value != "not_found" and not adjusted.sources:
                issues.append("answer has no verified source")
        if issues and (not adjusted.sources and adjusted.value != "not_found" and not adjusted.refused):
            adjusted.value = "not_found"
            adjusted.answer = "LaneSure's data does not hold a sourced answer to that."
        if adjusted.value != "not_found":
            due = deadline(draft.deadline_start, draft.deadline_days,
                           [clause.get("text", "") for clause in state["clauses"]])
            wants_date = ASKS_FOR_A_DATE.search(state["question_for_tools"]) or "{deadline}" in str(adjusted.value)
            if due and wants_date:
                adjusted.value = due
                if "{deadline}" not in adjusted.answer:
                    adjusted.answer = f"{adjusted.answer} The date is {due}."
            elif "{deadline}" in str(adjusted.value):  # code could not confirm the parts
                adjusted.value, adjusted.answer = "not_found", "I found the rule but could not work out a reliable date from it."
            adjusted.answer = adjusted.answer.replace("{deadline}", due or "the end of that period")
        # Pin any deterministic value (e.g. masked PII last-4) over the model's.
        forced = state.get("forced")
        if forced:
            adjusted.value = forced["value"]
            if forced.get("answer"):
                adjusted.answer = forced["answer"]
            for s in forced.get("sources", []):
                if s not in adjusted.sources:
                    adjusted.sources.append(s)
        return {"draft": adjusted.model_dump(), "trace": state["trace"] + [f"guard: {issues or 'ok'}"]}

    def decline_node(state: AskState) -> dict:
        reason = state["reply"] or state["authz"].get("reason") or "This is outside a claims desk's job."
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
        prior_messages = state.get("messages", [])
        old_messages = prior_messages[:max(0, len(prior_messages) + 2 - MESSAGE_LIMIT)]
        out = {
            "final": final, "trace": state["trace"] + ["finalize"],
            "messages": [
                *(RemoveMessage(id=msg.id) for msg in old_messages),
                HumanMessage(content=state["question"][:4000]),
                AIMessage(content=final["answer"]),
            ],
        }
        if state["route"] == "clarify":
            out.update(pending_question=state["question_for_tools"], last_claim_no=None, last_topic="")
        elif state["authz"].get("allow"):
            parsed = state["parsed"]
            sensitive = parsed.get("is_siu") or state["route"] == "privacy_lookup" or state["authz"].get("restricted")
            out.update(
                pending_question="",
                last_claim_no=None if sensitive else parsed.get("claim_no"),
                last_topic="" if sensitive else (state["topic_context"] or state["question_for_tools"]),
            )
        return out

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
        ("prepare", prepare), ("classify", classify), ("fixed_reply", fixed_reply),
        ("plan", plan), ("authorize", authz_node),
        ("gather", gather), ("compose", compose), ("guard", guard),
        ("decline", decline_node), ("clarify", clarify_node), ("finalize", finalize),
    ]:
        g.add_node(name, fn)

    g.add_edge(START, "prepare")
    g.add_edge("prepare", "classify")
    g.add_conditional_edges("classify", lambda state: bool(state["reply"]), {True: "fixed_reply", False: "plan"})
    g.add_edge("fixed_reply", "finalize")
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

    return g.compile(checkpointer=MemorySaver() if checkpointer is None else checkpointer)


def _city_in(question: str) -> str:
    # Minimal helper; a real build reads the city list from garages/customers.
    for city in ("Pune", "Mumbai", "Kolhapur", "Nagpur", "Nashik", "Thane"):
        if city.lower() in question.lower():
            return city
    return ""
