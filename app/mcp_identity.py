"""Bearer-token identity shared between our agent (the trusted launcher) and the
LaneSure MCP server.

The MCP server takes caller identity ONLY from a verified bearer token, never from
tool arguments. Tokens are static: the server loads a token->principal map once at
startup. So the agent and the server must agree on the same tokens.

We derive each token deterministically from a shared secret and the (role, id) pair,
so no token file has to be shipped between the two processes — the agent computes the
token it needs per request, and a provisioning pass writes the matching map for the
server. Staff roles are not row-scoped by id on the server (scope is 1=1), so every
staff caller of a role maps to one canonical token; customers are scoped to their own
customer_id, so each gets a token keyed to that id.
"""

from __future__ import annotations

import hashlib
import os

# Dev secret for local/synthetic data. Override in real deployments via env.
SECRET = os.environ.get("MCP_TOKEN_SECRET", "lanesure-dev-mcp-secret-change-me")

STAFF_ID = "STAFF"  # canonical id for staff tokens (server ignores id for staff scope)
ROLES = ("customer", "claims_executive", "claims_manager")


def token_for(role: str, caller_id: str) -> str:
    """A >=32 char bearer token for a (role, id). sha256 hex is 64 chars."""
    return hashlib.sha256(f"{SECRET}:{role}:{caller_id}".encode()).hexdigest()


def agent_token(role: str, caller_id: str) -> tuple[str, str, str]:
    """Return (token, principal_id, role) the agent should present for a caller.

    Staff callers collapse to a canonical id so a single staff token per role covers
    them; customers keep their own id so server-side row scoping applies.
    """
    pid = caller_id if role == "customer" else STAFF_ID
    return token_for(role, pid), pid, role
