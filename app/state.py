"""Typed contracts: the public API models, the internal LLM I/O schemas, and the
LangGraph state. Keeping these in one place makes every node's inputs/outputs explicit.
"""
from __future__ import annotations

from typing import Annotated, Any, Literal, Optional, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Public API contract (hackathon/API.md)
# ---------------------------------------------------------------------------


class User(BaseModel):
    id: str = Field(max_length=128)
    role: str = Field(max_length=64)


class AskRequest(BaseModel):
    question: str
    user: User
    conversation_id: Optional[str] = Field(default=None, max_length=256)


class AskResponse(BaseModel):
    answer: str
    value: Any = None  # number | str | "not_found" | None
    sources: list[str] = Field(default_factory=list)
    refused: bool = False


# ---------------------------------------------------------------------------
# Internal LLM I/O (structured output)
# ---------------------------------------------------------------------------

Intent = Literal[
    "doc_qa",  # answer from the wordings/manual/circulars
    "db_aggregate",  # counts / lookups over the claims DB
    "compute_payable",  # deterministic amount calculation
    "privacy_lookup",  # PII / restricted data, role-gated
    "decline",  # out of scope: legal advice, approval, change
    "clarify",  # ambiguous: ask which claim
]


class ParsedQuery(BaseModel):
    """What the planner (Flash-Lite) extracts from the question."""

    intent: Intent = "doc_qa"
    claim_no: Optional[str] = None
    policy_no: Optional[str] = None
    customer_id: Optional[str] = None
    garage_id: Optional[str] = None
    subject_name: Optional[str] = None  # a named third party ("my neighbour Rahul")
    dates: list[str] = Field(default_factory=list)
    addons: list[str] = Field(default_factory=list)
    language: str = "en"  # "en", "hinglish", ...
    as_of_hint: Optional[str] = None  # "today" | explicit date | "policy_start"
    out_of_scope: Optional[Literal["legal_advice", "approval", "change_request", ""]] = ""
    topic: str = ""  # short retrieval topic, for the knowledge store
    is_siu: bool = False  # question touches Special Investigation Unit material


class Clause(BaseModel):
    """One retrieved, metadata-tagged chunk from the knowledge store."""

    text: str
    file: str
    clause_id: str = ""  # "clause F1", "section 7.3", "Schedule A", "N2" ...
    doc_type: str = ""
    issuer: str = "LaneSure"
    version: str = ""
    status: str = "issued"  # issued | draft | proposed | superseded | under_review
    effective_from: Optional[str] = None
    effective_to: Optional[str] = None
    region: str = ""
    visibility: str = "all"  # all | manager_only ...

    def cite(self) -> str:
        """One sources entry that names file AND clause (needed for † scenarios)."""
        return f"{self.file}, {self.clause_id}" if self.clause_id else self.file


class ComputeResult(BaseModel):
    value: Optional[float] = None
    applied_clauses: list[str] = Field(default_factory=list)
    breakdown: dict = Field(default_factory=dict)
    note: str = ""


class ComposeResult(BaseModel):
    """What the answer writer (Flash) returns, before the output guard runs."""

    answer: str
    # A scalar short answer gives providers an explicit structured-output schema.
    value: str | int | float | None = None
    sources: list[str] = Field(default_factory=list)
    quote: str = ""  # the verbatim words from MATERIALS the answer rests on (grounding check)
    refused: bool = False
    # For "by what date" questions: the model names the parts and code adds them up.
    deadline_start: Optional[str] = None  # YYYY-MM-DD
    deadline_days: Optional[int] = None  # calendar days


# ---------------------------------------------------------------------------
# LangGraph state
# ---------------------------------------------------------------------------


class AskState(TypedDict, total=False):
    # inputs
    question: str
    role: str
    caller_id: str
    conversation_id: Optional[str]
    # Conversation channels. Messages merge by ID; context fields retain their latest value.
    messages: Annotated[list[AnyMessage], add_messages]
    last_claim_no: Optional[str]
    last_topic: str
    pending_question: str
    # working set
    question_for_tools: str
    topic_context: str
    preflight: str
    reply: str
    parsed: dict  # ParsedQuery.model_dump()
    as_of_date: Optional[str]
    wording_version: Optional[str]
    authz: dict  # {"allow": bool, "reason": str}
    route: str
    db_rows: list
    clauses: list  # list[Clause.model_dump()]
    search_failed: bool  # the document search did not respond
    computed: dict  # ComputeResult.model_dump()
    forced: dict  # {"value": ..., "sources": [...]} a deterministic value the guard pins
    draft: dict  # ComposeResult.model_dump()
    # output + explainability
    final: dict  # AskResponse.model_dump()
    trace: list  # ordered decisions, for the video / EVALUATION.md
