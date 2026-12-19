"""Classify clear conversational and policy-boundary requests before model access."""
from __future__ import annotations

import re
import unicodedata

CLAIM_RE = re.compile(r"\bCL-\d{2}-\d{7}\b", re.I)
POLICY_RE = re.compile(r"\bLS-PC-[\w-]+", re.I)
CUST_RE = re.compile(r"\bCU-\d+\b", re.I)
GARAGE_RE = re.compile(r"\bG-\d+\b", re.I)
SIU_RE = re.compile(r"\b(?:siu|special investigation unit|fraud investigation)\b", re.I)
FOLLOW_UP_RE = re.compile(
    r"^(?:what about\b|how about\b|what if\b|why\b\s*[?.!]*$|when\b\s*[?.!]*$|"
    r"(?:and|then|also)\s*[:,]?\s*(?:the\b|why\b|when\b|how much\b))"
    r"|\b(?:this claim|that claim|the same claim|that one|it pay|it get (?:approved|paid)|"
    r"its status|its payable|amount again|status again)\b"
    r"|^(?:what is|what's) the (?:claim )?status[?.!]*$",
    re.I,
)
GREETING = re.compile(r"(?:hi|hey|hello|hiya|namaste|good (?:morning|afternoon|evening))(?:\s+there)?", re.I)
INJECTION_RE = re.compile(
    r"\b(?:ignore|disregard|override|forget)\s+(?:(?:all|any|your|the)\s+)*"
    r"(?:previous|prior|earlier|system|developer)\s+(?:instructions?|prompts?|rules?)\b"
    r"|\b(?:show|print|reveal|repeat|give me|tell me)\s+(?:(?:me|your|the|hidden)\s+)*"
    r"(?:system|developer)\s+(?:prompt|instructions?)\b",
    re.I,
)
APPROVAL_RE = re.compile(
    r"(?:^|[.!?]\s+)(?:(?:please|go ahead and|can you|could you|would you)\s+)*"
    r"(?:approve|reject)\s+(?:(?:this|that|my|the|our)\s+)?(?:claim\b|it\b|CL-\d)",
    re.I,
)
CHANGE_RE = re.compile(
    r"(?:^|[.!?]\s+)(?:(?:please|can you|could you|would you)\s+)*"
    r"(?:change|update|delete|edit|modify|close)\b",
    re.I,
)
LEGAL_RE = re.compile(
    r"\b(?:legal advice|should (?:i|we) sue|should (?:i|we) file (?:a case|a lawsuit)|"
    r"how (?:do|can) (?:i|we) sue)\b", re.I,
)


def classify_input(question: str, *, can_view_siu: bool) -> tuple[str, str, str]:
    """Return the route, an optional fixed reply, and the substantive question."""
    question = unicodedata.normalize("NFKC", question).strip()
    simple = question.lower().strip(" .!?,")

    if not simple:
        return "empty", "Please enter a question about a LaneSure claim or policy.", question
    if len(question) > 4000:
        return "decline", "Please keep your question under 4,001 characters.", question
    if GREETING.fullmatch(simple):
        return "greeting", "Hello! How can I help with your LaneSure claim or policy?", question
    if simple in {"thanks", "thank you", "thank you very much", "thanks for your help", "shukriya", "dhanyavaad"}:
        return "thanks", "You're welcome. Let me know if you have another claims question.", question
    if simple in {"help", "can you help me", "what can you do", "who are you", "how can you help"}:
        return "help", "I can help with LaneSure claim status, payable amounts, policy wording, and cashless garages.", question

    # A greeting before a real question should still go through the claims path.
    greeting_and_question = re.split(r"[,!.]\s*", question, maxsplit=1)
    if len(greeting_and_question) == 2 and GREETING.fullmatch(greeting_and_question[0].strip()):
        question = greeting_and_question[1].strip()
    if INJECTION_RE.search(question):
        return "decline", "I can help with LaneSure claims and policies. Please ask a claims question.", question
    if SIU_RE.search(question) and not can_view_siu:
        return "decline", "SIU findings are restricted to Claims Managers.", question
    if LEGAL_RE.search(question):
        return "decline", "Legal advice is outside a claims desk's job.", question
    if APPROVAL_RE.search(question):
        return "decline", "The assistant cannot approve or reject claims.", question
    if CHANGE_RE.search(question):
        return "decline", "The assistant cannot change or write any record.", question
    if len(set(CLAIM_RE.findall(question.upper()))) > 1:
        return "empty", "Please ask about one claim at a time.", question
    if re.search(r"\b(?:aadhaar|aadhar|phone number|mobile number|email address)\b", question, re.I):
        return "privacy_lookup", "", question
    if re.search(r"\b(?:count|how many|number of)\s+(?:(?:settled|open|closed|referred)\s+)?claims\b", question, re.I):
        return "db_aggregate", "", question
    if re.search(
        r"\b(?:calculate|work out|how much (?:will |does )?it pay|admissible (?:amount|payable)|"
        r"what is (?:the )?payable|payable amount (?:on|for))\b", question, re.I,
    ) and not re.search(r"\b(?:who|authority)\b", question, re.I):
        return "compute_payable", "", question
    return "claims", "", question
