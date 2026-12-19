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

`/ask` accepts `question`, `user` (`id` and `role`), and an optional `conversation_id`. Send the
same ID, user ID, and role for each turn of a chat. Use a fresh conversation ID for a new chat.
Requests without an ID run independently. If two requests overlap for the same chat, the second
receives HTTP 409 and can be retried after the first finishes.

## Architecture

A **controlled LangGraph agent** (a fixed `StateGraph`, not a free ReAct loop) fronts two
sidecar backends. The LLM is boxed in: it parses the question and writes the final prose,
nothing more. Routing, authorization, SQL, arithmetic, PII masking, provenance and grounding are
deterministic — so the scoring rules (right value within ₹1, a source that names the deciding
clause, nothing private, correct `refused`) never ride on the model.

```
POST /ask
  prepare -> classify -> greeting / help / refusal -> finalize
                     \-> plan -> clarify / decline -> finalize
                              \-> authorize -> gather -> compose -> guard -> finalize

  gather calls, deterministically:
    • lanesure-mcp         claims DB queries + authoritative payable calculation
    • lanesure-retrieval   document retrieval (Chroma), garage status, authorisation lookup
  compose: OpenRouter (Qwen4) writes prose around the forced value + cited clauses
  guard:   verify grounding and pin values returned by deterministic tools
```

LangGraph keeps up to 12 messages in active state and resolves follow-ups against the previous
claims topic. Each turn starts with fresh evidence and authorization. Cloud Run shares a PostgreSQL
checkpointer across instances and revisions. Local runs use in-memory checkpoints when
`CHECKPOINT_DATABASE_URL` is unset. Browser chat display history is managed by the frontend.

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
| `graph.py` | LangGraph nodes, conditional routing and conversation state updates |
| `turns.py` | Pre-model intent checks for greetings, follow-ups and blocked requests |
| `checkpoints.py` | PostgreSQL checkpoints, local memory and per-conversation concurrency |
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
python eval/conversation_test.py
```

Set `CHECKPOINT_DATABASE_URL` to an expendable PostgreSQL database to also test persistence across
API restarts. The tests write checkpoints to the configured database.

## Deploy the Docker image to Cloud Run

[The GitHub Actions workflow](.github/workflows/cloud-run.yml) runs only when manually dispatched
on `v1`. Once the workflow file is on the default branch, open **Actions → Build and deploy
LaneSure API → Run workflow**, select `v1`, and start the run. It builds the Linux AMD64 image,
runs the offline and PostgreSQL tests, publishes the tested image to Artifact Registry with the
commit SHA as the tag, and deploys its digest to the existing Cloud Run service.

Add these under **GitHub repository → Settings → Secrets and variables → Actions → Variables**.

| Variable | Required value |
|---|---|
| `GCP_WORKLOAD_IDENTITY_PROVIDER` | Full resource name, such as `projects/PROJECT_NUMBER/locations/global/workloadIdentityPools/POOL/providers/PROVIDER` |
| `GCP_DEPLOY_SERVICE_ACCOUNT` | GitHub deployer service account email |
| `ARTIFACT_REGISTRY_REPOSITORY` | Existing Docker repository name in Artifact Registry, in the deployment region |
| `GCP_PROJECT_ID` | Defaults to `fde-academy-ragnarok` |
| `GCP_REGION` | Defaults to `asia-south1` |
| `CLOUD_RUN_SERVICE` | Defaults to `lanesure-app` |
| `CHECKPOINT_DATABASE_SECRET` | Secret Manager secret name, defaults to `lanesure-checkpoint-db-url` |

Before the first deploy:

1. Enable Cloud Run, Artifact Registry, IAM Credentials, Security Token Service, and Secret
   Manager in the Google Cloud project. Configure GitHub Workload Identity Federation for this
   repository and the `v1` ref. Allow the federated identity to impersonate the deployer
   (`roles/iam.workloadIdentityUser`). Give the deployer Artifact Registry Writer on the Docker
   repository, Cloud Run Developer on the existing service, and Service Account User on the
   Cloud Run runtime identity. [Google's Workload Identity Federation setup](https://docs.cloud.google.com/iam/docs/workload-identity-federation-with-deployment-pipelines)
2. Create a dedicated PostgreSQL database reachable from Cloud Run. The database user needs
   permission to create and update the LangGraph tables in its schema. Add its DSN as a version of
   the `lanesure-checkpoint-db-url` secret and grant the **runtime** identity Secret Manager Secret
   Accessor on that secret. For Cloud SQL over its Unix socket, attach the instance to `lanesure-app`,
   grant the runtime identity Cloud SQL Client, and set the DSN using
   `postgresql://USER:ENCODED_PASSWORD@/DB?host=/cloudsql/PROJECT:REGION:INSTANCE`.
   [Connect Cloud Run to Cloud SQL for PostgreSQL](https://docs.cloud.google.com/sql/docs/postgres/connect-run)
3. Keep the model, MCP, and retrieval settings on the existing Cloud Run service. The deploy
   command updates the image and the single checkpoint secret binding.

The hackathon API accepts the caller identity in the request body. Use authenticated identities
before handling real claims. PostgreSQL contains chat transcripts and checkpoint versions, so
limit database access and set retention for that data before production use.

## Score against the kit

```bash
python tools/runner.py --url https://lanesure-app-bkjcawicfq-el.a.run.app/ask \
  --questions scenarios/questions.jsonl --out answers.jsonl --timeout 90
python tools/score.py --answers answers.jsonl --scorecard SCORECARD.md
```

(Both are stdlib-only. `answers*.jsonl` hold live claim responses and are git-ignored.)

See `PRD.md`, `DECISIONS.md` and `EVALUATION.md` for the product spec, the engineering choices and
the measured results.
