"""Check an answer against its evidence, and do the date arithmetic the model must not do."""
from __future__ import annotations

import re
from datetime import date, timedelta

TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)*")
ASKS_FOR_A_DATE = re.compile(
    r"\b(?:by when|(?:by|on) (?:what|which) (?:date|day)|what date|deadline|last (?:date|day)|latest (?:date|day)|until when|when must)\b",
    re.I,
)
RANKS = {
    1: "policy or add-on wording: the contract with the customer",
    2: "circular: prevails over the manual and the SOP while in force",
    3: "internal manual, SOP or guideline: cannot change the wording",
    4: "bulletin or notice: cannot change the wording",
    5: "FAQ, brochure or sample call: for information only",
}


def _tokens(text: str) -> list[str]:
    """Words and numbers only, so "Fibreglass | 30%" and "Fibreglass: 30%" read the same. 4.7 stays one token."""
    return TOKEN.findall(str(text).replace(",", "").lower())


def match_source(source: str, cites: list[str]) -> str | None:
    """The retrieved citation that a source names. Extra words after it, such as "(tyres)", are allowed."""
    wanted = _tokens(source)
    found = [cite for cite in cites if cite and wanted[: len(_tokens(cite))] == _tokens(cite)]
    return max(found, key=len, default=None)


def quote_supported(quote: str, texts: list[str]) -> bool:
    """Every part of the quote appears word for word in one cited text. Punctuation and "..." are ignored."""
    parts = [_tokens(part) for part in re.split(r"\.{3}|…", quote or "")]
    parts = [part for part in parts if part]
    return bool(parts) and any(all(_inside(part, _tokens(text)) for part in parts) for text in texts)


def _inside(part: list[str], words: list[str]) -> bool:
    return any(words[i:i + len(part)] == part for i in range(len(words) - len(part) + 1))


def deadline(start: str | None, days: int | None, texts: list[str]) -> str | None:
    """start + days as "5 March 2026", only if a source states that number of days."""
    if not (start and days):
        return None
    if not any(re.search(rf"\b{days}\s+(?:calendar\s+)?days?\b", text, re.I) for text in texts):
        return None
    try:
        due = date.fromisoformat(start) + timedelta(days=days)
    except (ValueError, OverflowError):
        return None
    return f"{due.day} {due:%B %Y}"
