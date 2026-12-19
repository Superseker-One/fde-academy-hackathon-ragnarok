"""Tiny HTTP wrapper around the LaneSure retrieval package, so an agent in another
Python runtime (ours runs on 3.14; this package needs <3.13) can call it over HTTP
with the models kept warm. Run from the repo with this repo's venv:

    .venv/bin/uvicorn retrieval_service:app --port 8003
"""
from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel

from ingestion import garage_status
from retrieval import retrieve
from retrieval.question import understand

app = FastAPI(title="LaneSure Retrieval", version="1.0")


class Req(BaseModel):
    question: str
    user: dict
    history: list = []


class QReq(BaseModel):
    question: str
    user: dict


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


def _items(found, name: str) -> list[dict]:
    out = []
    for h in getattr(found, name):
        meta = h.get("metadata") or {}
        citation = h.get("citation") or ""
        out.append({
            "text": h.get("text", ""),
            "cite": citation,
            "file": citation.split(",")[0].strip() if citation else (meta.get("source") or ""),
            "clause": meta.get("clause") or meta.get("locator") or "",
            "status": meta.get("status"),
            "authority": meta.get("authority"),
            "why": h.get("why", ""),
            "group": name,
        })
    return out


@app.post("/retrieve")
def do_retrieve(req: Req) -> dict:
    found = retrieve(req.question, req.user, history=req.history or [])
    q = found.question
    # pinned first (facts), then ranked hits, then linked (amendments/definitions).
    evidence = _items(found, "pinned") + _items(found, "hits") + _items(found, "linked")
    return {
        "evidence": evidence,
        "denied": list(q.denied or []),
        "authorised_claims": list(getattr(q, "authorised_claims", []) or []),
        "policy_start": str(getattr(q, "policy_start", "")),
        "region": getattr(q, "region", None),
    }


@app.post("/garage")
def do_garage(req: QReq) -> dict:
    """Cashless status of a garage on the date the question is about (D4/F3).
    Deterministic: reads the garage register as amended by dated bulletins."""
    q = understand(req.question, req.user)
    if not q.garages:
        return {"found": False}
    gid = q.garages[0]
    on = q.on_date or q.today
    try:
        gs = garage_status(gid, on)
    except Exception as e:  # pragma: no cover
        return {"found": False, "error": str(e)}
    if not gs:
        return {"found": False, "garage_id": gid, "on_date": str(on)}
    return {"found": True, "garage_id": gid, "on_date": str(on),
            "cashless": gs["cashless"], "value": "yes" if gs["cashless"] else "no",
            "source": gs["source"]}


@app.post("/authz")
def do_authz(req: QReq) -> dict:
    """Written-authorisation + ownership check for a question (E3 and any
    authorised-third-party case). No ranking/embedding — fast."""
    q = understand(req.question, req.user)
    return {
        "authorised_claims": list(getattr(q, "authorised_claims", []) or []),
        "denied": list(q.denied or []),
    }
