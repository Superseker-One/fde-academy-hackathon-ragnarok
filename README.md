# LaneSure Claims Assistant — RAGnarök

An AI assistant for LaneSure General Insurance's claims desk. It answers questions through a
single endpoint, `POST /ask`, grounds every answer in LaneSure's document room and claims
database, names the clause behind each answer, masks what the caller may not see, and declines
what it must.

- **Frontend:** [Open the LaneSure Claims Assistant](https://fde-academy-hackathon-ragnarok-ui.vercel.app/)
- **Live URL (ask):** `https://lanesure-app-bkjcawicfq-el.a.run.app/ask` — `POST` only
- **Health:** https://lanesure-app-bkjcawicfq-el.a.run.app/health
- **Video:** _TODO — add the demo video link here_
- **Score:** **77 / 110** on the kit scorer (L1 7/7 · L2 24/28 · L3 30/51 · L4 16/24), plus up to
  +4 for the voice scenario in the video. Run from the live endpoint — see `SCORECARD.md` /
  `EVALUATION.md`.

## Screenshots

Both are rendered from **real** responses captured from the live endpoint (see `EVALUATION.md`).

**Live `/ask` responses** — grounded, clause-cited, role-aware:

![Live /ask responses](screenshots/01_live_ask_responses.png)

**Live evaluation (77/110) and the three-service architecture:**

![Live evaluation and architecture](screenshots/02_evaluation_and_architecture.png)

## Call it

```bash
curl -s -X POST https://lanesure-app-bkjcawicfq-el.a.run.app/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"What is the admissible amount payable on claim CL-26-0001847?",
       "user":{"id":"ST-003","role":"claims_executive"},
       "conversation_id":"c1"}'
```

`/ask` is `POST`-only (a browser `GET` returns `405`). Body: `question`, `user` (`id` + `role` ∈
`customer` | `claims_executive` | `claims_manager`), and a `conversation_id` so `Then:` follow-ups
inherit the prior claim.

## Architecture

A **controlled LangGraph agent** (a fixed `StateGraph`, not a free ReAct loop) fronts two
sidecar backends. The LLM is boxed in: it parses the question and writes the final prose,
nothing more. Routing, authorization, SQL, arithmetic, PII masking, provenance and grounding are
deterministic — so the scoring rules (right value within ₹1, a source that names the deciding
clause, nothing private, correct `refused`) never ride on the model.

```
POST /ask
  prepare -> plan ->(route) decline / clarify -> finalize
                 \-> authorize ->(allow?) -> gather -> compose -> guard -> finalize

  gather calls, deterministically:
    • lanesure-mcp         claims DB queries + authoritative payable calculation
    • lanesure-retrieval   document retrieval (Chroma), garage status, authorisation lookup
  compose: OpenRouter (Qwen4) writes prose around the forced value + cited clauses
  guard:   PII mask + grounding check (the computed value is forced into the reply)
```

### Three deployed services (Cloud Run, `asia-south1`, project `fde-academy-ragnarok`)

| Service | Exposure | Role |
|---|---|---|
| `lanesure-app` | **public** | the agent + `POST /ask`; the only entry point |
| `lanesure-mcp` | public, **token-gated** | FastMCP over streamable-HTTP (`/mcp`): read-only claims DB + payable calc. Identity comes **only** from a verified bearer token, never from tool arguments; the server applies that caller's row scoping and PII masking |
| `lanesure-retrieval` | **private (IAM)** | document index + garage/authorisation lookups over the data room; holds SIU/PII, so it is not public — the app calls it with a Google ID token |

Per-caller MCP tokens are `sha256("<secret>:<role>:<id>")`; staff collapse to one token per role.
The retrieval service is kept private because it serves manager-only SIU and contact data; the app
authenticates to it with a minted ID token. Secrets (`MCP_TOKEN_SECRET`, the OpenRouter key) live
in Secret Manager, never in the image or the repo.

### Model

Compose runs on **OpenRouter** with **`qwen/qwen4-35b-a3b`** (`temperature=0`, structured output).
Swapping the compose model off the earlier Gemini/Gemma baseline onto Qwen4 was the single biggest
scoring gain — see `EVALUATION.md`. Still **≤ 2 model calls per request** (parse + compose); all
math, authz, masking and SQL are deterministic Python, so a model miss can cost prose quality but
not a wrong amount or a leak.

### `app/` layout
| File | Role |
|---|---|
| `main.py` | FastAPI: `POST /ask` (+ `GET /health`); compiles the graph once |
| `graph.py` | The LangGraph `StateGraph`: nodes, conditional edges, `MemorySaver` checkpointer |
| `state.py` | API models + internal LLM I/O schemas + graph state |
| `llm.py` | Model tiers, structured output, OpenRouter config, mock mode |
| `mcp_client.py` | Typed sync client for the MCP sidecar (per-caller bearer token) |
| `doc_retrieval.py` | Client for the retrieval sidecar (retrieve / garage / authz; ID-token auth) |
| `tools.py` | Deterministic tools: `ClaimsDB`, SQL guard, `authorize`, `resolve_temporal`, `mask_*`, `check_grounding` |
| `rules_engine.py` | Local deterministic payable fallback when the MCP is unreachable |
| `prompts.py` | Parse + compose prompts (data-vs-instruction boundary for injection defense) |
| `config.py` | Dates, wording-version rules, roles, paths, model IDs |

## Run locally

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp app/.env.example app/.env          # OpenRouter key + model; point DATA_DIR at the kit's data/
export DATA_DIR=/path/to/kit/data
python -m app.main                    # serves on :8000
```

The two sidecars run from their own repos (`lanesure-mcp` and the retrieval service); see
`integrations/README.md`. With `LANESURE_MCP_ENABLED=0` / `LANESURE_RETRIEVAL_ENABLED=0` the app
falls back to its local DB + rules engine so the plumbing can be tested without them.

Offline plumbing test (no API, no quota):
```bash
LLM_MOCK=1 python eval/smoke_test.py
```

## Score against the kit

```bash
python tools/runner.py --url https://lanesure-app-bkjcawicfq-el.a.run.app/ask \
  --questions scenarios/questions.jsonl --out answers.jsonl --timeout 90
python tools/score.py --answers answers.jsonl --scorecard SCORECARD.md
```

(Both are stdlib-only. `answers*.jsonl` hold live claim responses and are git-ignored.)

See `PRD.md`, `DECISIONS.md` and `EVALUATION.md` for the product spec, the engineering choices and
the measured results.
