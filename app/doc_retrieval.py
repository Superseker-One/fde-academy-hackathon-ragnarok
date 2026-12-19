"""Client for the LaneSure retrieval service (ingestion + hybrid retrieval + rerank).

The retrieval package runs in its own Python 3.11 service (it needs <3.13 and heavy ML
deps); our agent calls it over HTTP for the doc_qa path. Returns the service's evidence
dict, or None when the service is unreachable so the graph can fall back to its stub.
"""

from __future__ import annotations

import logging
import os

log = logging.getLogger("ragnarok.retrieval")

BASE = os.environ.get("LANESURE_RETRIEVAL_BASE", "http://127.0.0.1:8003")
URL = os.environ.get("LANESURE_RETRIEVAL_URL", BASE + "/retrieve")


def enabled() -> bool:
    return os.environ.get("LANESURE_RETRIEVAL_ENABLED", "1") == "1"


def _auth_headers() -> dict:
    """When the retrieval service is a private Cloud Run URL, authenticate with a
    Google-signed ID token (audience = the service URL). On localhost this is a no-op."""
    if not (BASE.startswith("https://") and BASE.endswith(".run.app")):
        return {}
    try:
        import google.auth.transport.requests
        import google.oauth2.id_token
        tok = google.oauth2.id_token.fetch_id_token(
            google.auth.transport.requests.Request(), BASE)
        return {"Authorization": f"Bearer {tok}"}
    except Exception as e:  # pragma: no cover
        log.warning("id-token fetch failed (%s)", type(e).__name__)
        return {}


def _post(path: str, payload: dict, timeout: float = 60):
    import httpx

    try:
        r = httpx.post(BASE + path, json=payload, timeout=timeout, headers=_auth_headers())
        r.raise_for_status()
        return r.json()
    except Exception as e:
        log.warning("retrieval %s failed (%s)", path, type(e).__name__)
        return None


def retrieve_docs(question: str, role: str, caller_id: str, history: list | None = None):
    payload = {"question": question, "user": {"id": caller_id, "role": role}, "history": history or []}
    for _ in range(2):  # one retry: a busy service must not look like "not in the data"
        found = _post("/retrieve", payload, timeout=40)
        if found is not None:
            return found
    return None


def garage(question: str, role: str, caller_id: str):
    """Deterministic garage cashless status (D4/F3): {found, value, source, ...} or None."""
    return _post("/garage", {"question": question, "user": {"id": caller_id, "role": role}}, timeout=20)


def authz(question: str, role: str, caller_id: str):
    """Written-authorisation + ownership check (E3): {authorised_claims, denied} or None."""
    return _post("/authz", {"question": question, "user": {"id": caller_id, "role": role}}, timeout=20)
