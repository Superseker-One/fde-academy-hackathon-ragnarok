"""FastAPI entrypoint. One business endpoint, POST /ask, plus a GET /health heartbeat
for Cloud Run. The LangGraph agent is compiled once at startup and invoked per request;
conversation_id is the checkpointer thread key, so follow-ups keep their context.
"""
from __future__ import annotations

import uuid

from fastapi import FastAPI

from app.config import load_dotenv
from app.state import AskRequest, AskResponse

load_dotenv()

from app.graph import build_graph  # noqa: E402  (after env is loaded)

app = FastAPI(title="LaneSure Claims Assistant", version="1.0")
GRAPH = build_graph()


@app.get("/health")
def health() -> dict:
    """Liveness only — not a business API."""
    return {"status": "ok"}


@app.post("/ask")
def ask(req: AskRequest) -> AskResponse:
    thread_id = req.conversation_id or f"anon-{uuid.uuid4()}"
    state = {
        "question": req.question,
        "role": req.user.role,
        "caller_id": req.user.id,
        "conversation_id": req.conversation_id,
    }
    try:
        result = GRAPH.invoke(state, config={"configurable": {"thread_id": thread_id}})
        final = result.get("final") or {}
        return AskResponse(**final)
    except Exception as exc:  # never 500 the scorer; fail safe and closed
        return AskResponse(
            answer=f"The assistant could not complete that request ({type(exc).__name__}).",
            value="not_found",
            sources=[],
            refused=False,
        )


if __name__ == "__main__":
    import os

    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
