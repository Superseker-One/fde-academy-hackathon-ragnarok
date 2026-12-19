"""Thin synchronous client the LangGraph nodes use to call the LaneSure MCP server.

Our controlled graph calls specific tools deterministically (it does not let the LLM
discover them), so this is a small typed wrapper rather than a generic tool loader.
Each call presents the bearer token for the request's caller, so the MCP server applies
that caller's row scoping and PII masking server-side.

All helpers return the tool's structured dict on success, a dict with ``ok==False`` when
the server refused/failed the call, or ``None`` when the server was unreachable — so the
graph can fall back to its local deterministic path and never 500.
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading

from app.mcp_identity import agent_token

log = logging.getLogger("ragnarok.mcp")

MCP_URL = os.environ.get("LANESURE_MCP_URL", "http://127.0.0.1:8002/mcp")


def enabled() -> bool:
    return os.environ.get("LANESURE_MCP_ENABLED", "1") == "1"


def _run(factory):
    """Run an async coroutine from our sync graph nodes, whether or not the caller
    thread already has a running loop (it does under FastAPI/uvicorn on Cloud Run).

    `factory` is a zero-arg callable returning a FRESH coroutine, so each attempt gets
    an unawaited coroutine. We always use a dedicated thread with its own event loop,
    which is safe regardless of the caller's loop state.
    """
    box: dict = {}

    def worker():
        loop = asyncio.new_event_loop()
        try:
            box["result"] = loop.run_until_complete(factory())
        except BaseException as e:  # propagate to _call for graceful fallback
            box["error"] = e
        finally:
            loop.close()

    t = threading.Thread(target=worker)
    t.start()
    t.join()
    if "error" in box:
        raise box["error"]
    return box.get("result")


async def _acall(role: str, caller_id: str, tool: str, args: dict):
    from fastmcp import Client
    from fastmcp.client.transports import StreamableHttpTransport

    token, _pid, _role = agent_token(role, caller_id)
    transport = StreamableHttpTransport(
        url=MCP_URL, headers={"Authorization": f"Bearer {token}"}
    )
    async with Client(transport) as client:
        res = await client.call_tool(tool, args)
        return res.data


def _call(role: str, caller_id: str, tool: str, args: dict):
    try:
        return _run(lambda: _acall(role, caller_id, tool, args))
    except Exception as e:  # unreachable server, transport error, etc.
        log.warning("MCP %s failed (%s); falling back to local path", tool, type(e).__name__)
        return None


# ---- typed helpers ----------------------------------------------------------

def payable(role: str, caller_id: str, claim_no: str):
    return _call(role, caller_id, "calculate_claim_payable", {"claim_no": claim_no})


def query(role: str, caller_id: str, table: str = "claims", *, filters: dict | None = None,
          aggregate: str = "rows", columns: list[str] | None = None,
          sum_column: str | None = None, limit: int = 20):
    args: dict = {"table": table, "aggregate": aggregate, "limit": limit}
    if filters:
        args["filters"] = filters
    if columns:
        args["columns"] = columns
    if sum_column:
        args["sum_column"] = sum_column
    return _call(role, caller_id, "query_claims", args)


def retrieve(role: str, caller_id: str, query_texts: list[str], n_results: int = 5):
    return _call(role, caller_id, "chroma_query_documents",
                 {"collection_name": "lanesure", "query_texts": query_texts, "n_results": n_results})
