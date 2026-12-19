# Key decisions

### 1. A controlled LangGraph graph, not a free ReAct agent
**Choice:** a fixed `StateGraph` where nodes call tools imperatively; the LLM only parses and
composes. **Trade-off:** less autonomous/flexible than a tool-calling agent, and more wiring code,
but deterministic and predictable — which is what the scoring rewards (value within ₹1, correct
`refused`, nothing private). It also caps token use, which matters on Gemini's free tier.

### 2. OpenRouter for the LLM, with a tiered, env-gated model
**Choice:** one OpenAI-compatible provider (OpenRouter) configured by `FALLBACK_*` env vars, at
`temperature=0` with structured output, ≤ 2 calls per request (parse + compose). The compose model
is a single env var (`FALLBACK_MODEL`), so it can be swapped without a rebuild. We started on a
Gemini/Gemma-class baseline and **moved compose to `qwen/qwen4-35b-a3b`**. **Trade-off:** we depend
on a paid provider rather than a free tier, but we get reliable quota on judging night and much
better clause extraction/instruction-following — the swap alone moved the score from 64 to 77
(`EVALUATION.md`). Because the model only writes prose, a bad model night costs quality, not a
wrong amount.

### 3. The LLM never does math, authz, masking or SQL
**Choice:** arithmetic (`rules_engine.py`), authorization (`authorize`), PII masking (`mask_*`),
SQL validation (`validate_sql`) and grounding (`check_grounding`) are deterministic code.
**Trade-off:** more code than "ask the model nicely", but every scoring rule maps to a tested,
reproducible component instead of a probabilistic one. `check_grounding` forces the computed value
into the reply, so the LLM can't corrupt an amount.

### 5. Two sidecar backends behind the agent, not one monolith
**Choice:** the agent calls a **claims-data MCP** (`lanesure-mcp`: read-only DB + payable calc) and
a **retrieval service** (Chroma document index + garage/authorisation lookups) as separate Cloud
Run services, each with a local fallback in the app. **Trade-off:** three services to deploy and
wire instead of one process, but it keeps the sensitive stores (SIU/PII) isolated, lets the
calculator own and version its rule manifest, and lets each piece scale and fail independently. The
app degrades to its local DB + rules engine if a sidecar is unreachable rather than 500-ing.

### 6. Identity from a verified token, and the sensitive store stays private
**Choice:** the MCP server derives the caller from a **verified bearer token only** — never from
tool arguments — so a caller cannot claim a role it was not issued; row scoping and PII masking
happen server-side. The retrieval service (which serves manager-only SIU and contact data) is
deployed **IAM-private**, and the app calls it with a minted Google ID token. Secrets live in
Secret Manager. **Trade-off:** more moving parts in auth (token derivation must match on both
sides; the app needs `run.invoker` on retrieval), but a leaked or spoofed argument can't widen
access, and the data room's private material is never exposed on an open endpoint.

### 4. One endpoint, `POST /ask`; `conversation_id` as the thread key
**Choice:** a single business endpoint; `conversation_id` keys a LangGraph `MemorySaver`
checkpointer so "Then:" follow-ups inherit the prior claim. **Trade-off:** in-memory state resets
on redeploy/scale-to-zero (fine because follow-ups are back-to-back); a file/SQLite checkpointer
would persist but adds ops overhead not worth it for the hackathon.
