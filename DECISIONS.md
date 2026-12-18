# Key decisions

### 1. A controlled LangGraph graph, not a free ReAct agent
**Choice:** a fixed `StateGraph` where nodes call tools imperatively; the LLM only parses and
composes. **Trade-off:** less autonomous/flexible than a tool-calling agent, and more wiring code,
but deterministic and predictable — which is what the scoring rewards (value within ₹1, correct
`refused`, nothing private). It also caps token use, which matters on Gemini's free tier.

### 2. Gemini Flash, tiered, with an env-gated fallback
**Choice:** `gemini-2.5-flash-lite` for the planner/routing, `gemini-2.5-flash` for the final
compose, both at `temperature=0` with structured output; an optional OpenAI-compatible fallback
(`FALLBACK_*`) via `.with_fallbacks()`. **Trade-off:** standardising on one provider is simpler,
but free-tier RPD/RPM is small, so we (a) keep ≤ 2 LLM calls per request and (b) leave a dark
fallback slot to switch on for judging night. A 429 with no fallback is zero points.

### 3. The LLM never does math, authz, masking or SQL
**Choice:** arithmetic (`rules_engine.py`), authorization (`authorize`), PII masking (`mask_*`),
SQL validation (`validate_sql`) and grounding (`check_grounding`) are deterministic code.
**Trade-off:** more code than "ask the model nicely", but every scoring rule maps to a tested,
reproducible component instead of a probabilistic one. `check_grounding` forces the computed value
into the reply, so the LLM can't corrupt an amount.

### 4. One endpoint, `POST /ask`; `conversation_id` as the thread key
**Choice:** a single business endpoint; `conversation_id` keys a LangGraph `MemorySaver`
checkpointer so "Then:" follow-ups inherit the prior claim. **Trade-off:** in-memory state resets
on redeploy/scale-to-zero (fine because follow-ups are back-to-back); a file/SQLite checkpointer
would persist but adds ops overhead not worth it for the hackathon.
