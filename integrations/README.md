# Integrations — MCP calc + document retrieval

The agent (`app/`) is the controlled LangGraph. Two deterministic backends run as
separate HTTP services so the graph never does arithmetic or ranking itself. Both
are **LLM-free** — only the agent's parse/compose steps call a model — so they can
be exercised in tests without spending model quota.

## 1. Payable / DB — `lanesure-mcp` (FastMCP, port 8002)

Repo: https://github.com/bharathparsam/lanesure-mcp

Owns the payable rules (per-version rates, age-banded depreciation, deductibles,
total-loss > 75% IDV, ZD eligibility, consumables cap) and scoped DB access.
The agent is an MCP client (`app/mcp_client.py`) with per-caller bearer tokens
derived in `app/mcp_identity.py` (customers scoped to their own id; staff collapse
to one canonical token per role).

```bash
# provision the token map the server verifies against (writes .mcp_tokens.json, gitignored)
./.venv/bin/python tools/provision_mcp_tokens.py

# run the server
DATA_DIR="$(pwd)/data" \
LANESURE_MCP_TOKENS_FILE="$(pwd)/.mcp_tokens.json" \
PYTHONPATH="/path/to/lanesure-mcp/mcp" \
./.venv/bin/python /path/to/lanesure-mcp/mcp/run_server.py --transport http --port 8002
```

Agent env: `LANESURE_MCP_ENABLED=1`, `MCP_URL=http://127.0.0.1:8002/mcp`,
`MCP_TOKEN_SECRET=<same secret used to provision>`.

## 2. Document retrieval — `ragnorak_hackathon` (FastAPI, port 8003)

Repo: https://github.com/shabarish2612/ragnorak_hackathon

Ingestion builds a Chroma index (`lanesure_docs` + manager-only
`lanesure_restricted`); retrieval does hybrid vector + BM25, cross-encoder rerank,
access filters, amendment chaining, and the written-authorisation / garage-register
logic. The retrieval package needs Python < 3.13, so it runs in its own 3.11 venv.

`retrieval_service.py` (vendored here) wraps the package as HTTP:

| endpoint      | purpose                                                            |
|---------------|--------------------------------------------------------------------|
| `GET /health` | liveness                                                           |
| `POST /retrieve` | evidence (clauses + cites), `denied`, `authorised_claims`       |
| `POST /garage`   | deterministic cashless status on a date → `{value, source}` (D4/F3) |
| `POST /authz`    | written-authorisation + ownership check → `{authorised_claims, denied}` (E3) |

```bash
# in the ragnorak checkout, 3.11 venv, with the index built
cp integrations/retrieval_service.py /path/to/ragnorak_hackathon/retrieval_service.py
cd /path/to/ragnorak_hackathon
TODAY=2026-12-18 ./.venv/bin/uvicorn retrieval_service:app --host 127.0.0.1 --port 8003
```

Agent env: `LANESURE_RETRIEVAL_ENABLED=1`, `LANESURE_RETRIEVAL_BASE=http://127.0.0.1:8003`.

Both services degrade gracefully: if a backend is unreachable, the client returns
`None` and the graph falls back to its local engine / stub rather than erroring.
