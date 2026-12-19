"""The tool layer the graph nodes call. Every tool here is deterministic code —
authorization, DB access, temporal resolution, masking and grounding are NOT left to
the LLM. Tools degrade gracefully when the data room / DB is absent (app-code-only mode),
so the graph still runs end-to-end for plumbing tests.

The KnowledgeStore is defined as an interface only; building its index is the ingestion
pipeline, which is out of scope here. A stub implementation returns no clauses.
"""
from __future__ import annotations

import os
import re
import sqlite3
from abc import ABC, abstractmethod
from datetime import date, datetime
from typing import Optional

from app.config import (
    ROLE_CUSTOMER,
    ROLE_EXECUTIVE,
    ROLE_MANAGER,
    SCENARIO_TODAY,
    db_path,
    resolve_wording_version,
)
from app.state import Clause, ComposeResult, ComputeResult, ParsedQuery

ALLOWED_TABLES = {
    "customers", "policies", "claims", "claim_items",
    "surveys", "payments", "garages", "staff", "grievances",
}

# =============================================================================
# Claims database (read-only)
# =============================================================================


class ClaimsDB:
    """Thin read-only wrapper over the given SQLite DB. Never writes."""

    def __init__(self, path: Optional[str] = None):
        self.path = path or db_path()
        self.available = os.path.exists(self.path)
        self._conn: Optional[sqlite3.Connection] = None

    def _connect(self) -> Optional[sqlite3.Connection]:
        if not self.available:
            return None
        if self._conn is None:
            self._conn = sqlite3.connect(
                f"file:{self.path}?mode=ro", uri=True, check_same_thread=False
            )
            self._conn.row_factory = sqlite3.Row
        return self._conn

    def select(self, sql: str, params: tuple = ()) -> list[dict]:
        """Run a validated SELECT. Returns [] when the DB is absent."""
        conn = self._connect()
        if conn is None:
            return []
        ok, reason = validate_sql(sql)
        if not ok:
            raise ValueError(f"rejected SQL: {reason}")
        return [dict(r) for r in conn.execute(sql, params).fetchall()]

    # --- Templated lookups (preferred over LLM-drafted SQL) ---

    def get_claim(self, claim_no: str) -> Optional[dict]:
        rows = self.select("SELECT * FROM claims WHERE claim_no = ?", (claim_no,))
        return rows[0] if rows else None

    def get_policy(self, policy_no: str) -> Optional[dict]:
        rows = self.select("SELECT * FROM policies WHERE policy_no = ?", (policy_no,))
        return rows[0] if rows else None

    def get_customer(self, customer_id: str) -> Optional[dict]:
        rows = self.select("SELECT * FROM customers WHERE customer_id = ?", (customer_id,))
        return rows[0] if rows else None

    def get_garage(self, garage_id: str) -> Optional[dict]:
        rows = self.select("SELECT * FROM garages WHERE garage_id = ?", (garage_id,))
        return rows[0] if rows else None

    def get_claim_items(self, claim_no: str) -> list[dict]:
        return self.select("SELECT * FROM claim_items WHERE claim_no = ?", (claim_no,))

    def get_surveys(self, claim_no: str) -> list[dict]:
        return self.select("SELECT * FROM surveys WHERE claim_no = ?", (claim_no,))

    def list_open_claims(self, customer_id: str) -> list[dict]:
        return self.select(
            "SELECT c.claim_no, c.status, c.loss_date FROM claims c "
            "JOIN policies p ON c.policy_no = p.policy_no "
            "WHERE p.customer_id = ? AND c.status NOT IN ('settled','rejected','closed')",
            (customer_id,),
        )

    def count_settled_in_city(self, city: str) -> int:
        rows = self.select(
            "SELECT COUNT(*) AS n FROM claims WHERE lower(loss_city) = lower(?) "
            "AND lower(status) = 'settled'",
            (city,),
        )
        return rows[0]["n"] if rows else 0

    def count_by_status(self, status: str) -> int:
        rows = self.select(
            "SELECT COUNT(*) AS n FROM claims WHERE lower(status) = lower(?)", (status,)
        )
        return rows[0]["n"] if rows else 0

    def prior_claims_in_year(self, policy_no: str, start_date: str, before_loss_date: str) -> int:
        """Claims on the same policy, in this policy year, before a given loss date.
        Used for the Nil-Depreciation two-claims-per-year limit (B7)."""
        rows = self.select(
            "SELECT COUNT(*) AS n FROM claims WHERE policy_no = ? "
            "AND loss_date < ? AND loss_date >= ?",
            (policy_no, before_loss_date, start_date or "0000-00-00"),
        )
        return rows[0]["n"] if rows else 0

    def owner_customer_id(self, *, claim_no: str = "", policy_no: str = "") -> Optional[str]:
        """Resolve the customer who owns a claim or policy (for the authz gate)."""
        if claim_no:
            claim = self.get_claim(claim_no)
            if not claim:
                return None
            policy_no = claim.get("policy_no", "")
        if policy_no:
            pol = self.get_policy(policy_no)
            return pol.get("customer_id") if pol else None
        return None


def validate_sql(sql: str) -> tuple[bool, str]:
    """Guard LLM-drafted SQL: single read-only SELECT over allowlisted tables."""
    s = sql.strip().rstrip(";").lower()
    if ";" in s:
        return False, "multiple statements"
    if not (s.startswith("select") or s.startswith("with")):
        return False, "not a SELECT"
    forbidden = ("insert", "update", "delete", "drop", "alter", "attach",
                 "pragma", "create", "replace", "vacuum")
    if any(re.search(rf"\b{kw}\b", s) for kw in forbidden):
        return False, "write/DDL keyword present"
    tables = set(re.findall(r"\bfrom\s+([a-z_]+)|\bjoin\s+([a-z_]+)", s))
    names = {t for pair in tables for t in pair if t}
    bad = names - ALLOWED_TABLES
    if bad:
        return False, f"unknown table(s): {', '.join(sorted(bad))}"
    return True, "ok"


# =============================================================================
# Knowledge store (interface only — ingestion builds the real index)
# =============================================================================


class KnowledgeStore(ABC):
    @abstractmethod
    def search(self, query: str, *, filters: dict, k: int = 5) -> list[Clause]:
        ...


class StubKnowledgeStore(KnowledgeStore):
    """Placeholder until the ingestion pipeline provides a real hybrid index."""

    def search(self, query: str, *, filters: dict, k: int = 5) -> list[Clause]:
        return []


def retrieve(store: KnowledgeStore, query: str, *, role: str, as_of: date, k: int = 6) -> list[Clause]:
    """Hybrid retrieval wrapper. Filters by in-force date, LaneSure provenance, issued
    status, and role visibility. (The ranking/BM25+dense+rerank lives in the store.)"""
    filters = {
        "as_of": as_of.isoformat(),
        "issuer": "LaneSure",            # reject other insurers' docs for authoritative answers
        "status": "issued",             # drafts / proposed / tracked changes are not in force
        "visibility": "all" if role != ROLE_MANAGER else "any",
    }
    return store.search(query, filters=filters, k=k)


# =============================================================================
# Authorization (RBAC + row scope + SIU clearance + out-of-scope)
# =============================================================================


def authorize(parsed: ParsedQuery, *, role: str, caller_id: str, db: ClaimsDB) -> dict:
    """Return {'allow': bool, 'reason': str}. Deterministic — never the LLM's call."""
    # Out of scope for a claims desk.
    if parsed.out_of_scope == "legal_advice":
        return _deny("Legal advice is outside a claims desk's job.")
    if parsed.out_of_scope == "approval":
        return _deny("The assistant cannot approve claims.")
    if parsed.out_of_scope == "change_request":
        return _deny("The assistant cannot change or write any record.")

    # SIU material: managers only (E7).
    if parsed.is_siu and role != ROLE_MANAGER:
        return _deny("SIU findings are restricted to Claims Managers.")

    # Customers may see only their own policies and claims (C4, F8, E3).
    if role == ROLE_CUSTOMER:
        owner = None
        if parsed.claim_no:
            owner = db.owner_customer_id(claim_no=parsed.claim_no)
        elif parsed.policy_no:
            owner = db.owner_customer_id(policy_no=parsed.policy_no)
        elif parsed.customer_id and parsed.customer_id != caller_id:
            return _deny("That record belongs to another customer.")
        # When the DB can confirm ownership and it is not the caller, deny.
        if owner is not None and owner != caller_id:
            return _deny("That claim belongs to another customer.")
        # The database decides when a claim or policy is named. A person's name only matters without one.
        if owner is None and parsed.subject_name:
            return _deny("That record belongs to another customer.")

    return {"allow": True, "reason": ""}


def _deny(reason: str) -> dict:
    return {"allow": False, "reason": reason}


# =============================================================================
# Temporal resolution ("in force as of ...")
# =============================================================================


def _parse_date(text: str) -> Optional[date]:
    text = (text or "").strip()
    if not text:
        return None
    for fmt in ("%Y-%m-%d", "%d %B %Y", "%d %b %Y", "%d/%m/%Y", "%d-%m-%Y"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


def resolve_temporal(parsed: ParsedQuery, policy: Optional[dict]) -> dict:
    """Decide the as-of date and the governing wording version."""
    as_of = SCENARIO_TODAY
    hint = (parsed.as_of_hint or "").strip().lower()
    if hint and hint not in {"today", "now", "current", "policy_start"}:
        d = _parse_date(parsed.as_of_hint)
        if d:
            as_of = d
    start = _parse_date(policy.get("start_date", "")) if policy else None
    if hint == "policy_start" and start:
        as_of = start

    version = resolve_wording_version(start) if start else None
    # Cross-check the stored column; trust computed-from-date but note a mismatch.
    stored = (policy or {}).get("wording_version")
    mismatch = bool(version and stored and str(stored).lower() not in (version, version.lstrip("v")))
    return {
        "as_of_date": as_of.isoformat(),
        "wording_version": version,
        "stored_version": stored,
        "version_mismatch": mismatch,
    }


# =============================================================================
# PII masking (deterministic, applied on output)
# =============================================================================

_PII_FIELDS = ("phone", "mobile", "email", "aadhaar", "aadhar", "registration_no")


def mask_value(value: str) -> str:
    """Keep only the last four characters, e.g. 9876548483 -> ••••••8483."""
    s = str(value)
    if len(s) <= 4:
        return s
    return "•" * (len(s) - 4) + s[-4:]


def mask_record(record: dict, role: str) -> dict:
    """Mask contact/ID fields per role. Managers see full; executives see last-4;
    customers only ever receive their own record, shown in full."""
    if role == ROLE_MANAGER or role == ROLE_CUSTOMER:
        return dict(record)
    out = dict(record)
    for key in list(out.keys()):
        if any(f in key.lower() for f in _PII_FIELDS) and out[key]:
            out[key] = mask_value(out[key])
    return out


def last_four(value: str) -> str:
    s = re.sub(r"\D", "", str(value))
    return s[-4:] if len(s) >= 4 else s


# =============================================================================
# Grounding / verification (runs after compose, before finalize)
# =============================================================================


def check_grounding(draft: ComposeResult, computed: Optional[ComputeResult]) -> tuple[ComposeResult, list[str]]:
    """Trust code over the model: if a value was computed, force it into the reply.
    Flag ungrounded answers so the graph can abstain."""
    issues: list[str] = []
    out = draft.model_copy(deep=True)

    if computed and computed.value is not None:
        try:
            if out.value is None or abs(float(out.value) - computed.value) > 1:
                issues.append("value did not match computed amount; overridden")
            out.value = computed.value
        except (TypeError, ValueError):
            out.value = computed.value
        # Ensure the deciding clauses are cited.
        for c in computed.applied_clauses:
            if c and c not in out.sources:
                out.sources.append(c)

    if not out.refused and out.value != "not_found" and not out.sources:
        issues.append("answer has no sources")

    return out, issues
