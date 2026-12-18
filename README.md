# LaneSure Claims Assistant — RAGnarök

An AI assistant for LaneSure General Insurance's claims desk. It answers questions through a
single endpoint, `POST /ask`, grounds every answer in LaneSure's documents and claims database,
names the clause behind each answer, and declines what it must.

- **Live URL:** _TODO (Cloud Run)_
- **Video:** _TODO_

## Architecture

A **controlled LangGraph agent** with **Google Gemini Flash** (free tier) as the only LLM.
The model is boxed in: it parses the question and writes the final prose, nothing more.
Routing, authorization, SQL, arithmetic, PII masking, provenance and grounding are deterministic
Python — so the four scoring rules (right value within ₹1, right source, nothing private, correct
`refused`) never depend on the model.

```
POST /ask -> prepare -> plan(Flash-Lite) ->(route)
   decline / clarify            -> finalize
   else -> authorize ->(allow?) -> gather(DB · temporal · retrieve · compute)
                                 -> compose(Flash) -> guard(mask + grounding) -> finalize
```

Per request: **≤ 2 Gemini calls** (parse + compose). See `DECISIONS.md`.

### `app/` layout
| File | Role |
|---|---|
| `main.py` | FastAPI: `POST /ask` (+ `GET /health`); compiles the graph once |
| `graph.py` | The LangGraph `StateGraph`: nodes, conditional edges, checkpointer |
| `state.py` | API models + internal LLM I/O schemas + graph state |
| `llm.py` | Gemini Flash tiers, structured output, env-gated fallback, mock mode |
| `tools.py` | Deterministic tools: `ClaimsDB`, SQL guard, `authorize`, `resolve_temporal`, `mask_*`, `check_grounding`, `KnowledgeStore` interface |
| `rules_engine.py` | Deterministic payable calculation (reproduces B4 = ₹35,970) |
| `prompts.py` | Parse + compose prompts (data-vs-instruction boundary for injection defense) |
| `config.py` | Dates, wording-version rules, roles, paths, model IDs |

> **Scope note:** this repo currently implements the agent, the Gemini integration and the tool
> layer. The **ingestion pipeline** (OCR/ASR/embedding that fills `KnowledgeStore`) is stubbed —
> `StubKnowledgeStore` returns no clauses, so document questions answer `not_found` until it is
> built. The claims DB and rules engine are fully wired.

## Run locally
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp app/.env.example app/.env          # paste your GOOGLE_API_KEY (https://aistudio.google.com)
# point the agent at the data room (the kit's data/ folder):
export DATA_DIR=/path/to/kit/data
python -m app.main                    # serves on :8000
```

Offline plumbing test (no API, no quota):
```bash
LLM_MOCK=1 python eval/smoke_test.py
```

Score against the kit:
```bash
python tools/runner.py --url http://127.0.0.1:8000/ask --questions scenarios/questions.jsonl --out answers.jsonl
python tools/score.py --scorecard SCORECARD.md
```
