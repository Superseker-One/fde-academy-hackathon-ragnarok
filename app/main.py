"""FastAPI entry point for the LaneSure claims assistant."""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from app.config import load_dotenv
from app.state import AskRequest, AskResponse

load_dotenv()

from app.checkpoints import ConversationBusy, TurnAdmission, checkpoint_store, conversation_key
from app.graph import build_graph

log = logging.getLogger("ragnarok.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    dsn = os.environ.get("CHECKPOINT_DATABASE_URL", "").strip()
    if os.environ.get("K_SERVICE") and not dsn:
        raise RuntimeError("Cloud Run requires CHECKPOINT_DATABASE_URL")
    with checkpoint_store(dsn) as saver:
        app.state.graph = build_graph(checkpointer=saver)
        app.state.stateless_graph = build_graph(checkpointer=False)
        app.state.admission = TurnAdmission(dsn)
        yield


app = FastAPI(title="LaneSure Claims Assistant", version="1.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    """Liveness only."""
    return {"status": "ok"}


@app.post("/ask")
def ask(req: AskRequest) -> AskResponse:
    conversation_id = (req.conversation_id or "").strip()
    state = {
        "question": req.question,
        "role": req.user.role,
        "caller_id": req.user.id,
        "conversation_id": conversation_id or None,
    }
    try:
        if conversation_id:
            thread_id = conversation_key(req.user.id, req.user.role, conversation_id)
            with app.state.admission.claim(thread_id):
                result = app.state.graph.invoke(
                    state, config={"configurable": {"thread_id": thread_id}}, durability="sync",
                )
        else:
            result = app.state.stateless_graph.invoke(state)
        return AskResponse.model_validate(result["final"])
    except ConversationBusy as exc:
        raise HTTPException(
            status_code=409, detail="A turn is still running for this conversation. Retry when it completes.",
        ) from exc
    except Exception as exc:  # Keep the scoring API's response shape on failure.
        log.warning("Ask failed (%s)", type(exc).__name__)
        return AskResponse(
            answer="The assistant could not complete that request. Please try again.",
            value="not_found",
        )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
