"""Gemini Flash integration.

Design goals (see DECISIONS.md):
  * Two tiers, both temperature 0 for determinism:
      - lite  (gemini-2.5-flash-lite): cheap, high-RPD -> planner / routing
      - flash (gemini-2.5-flash):      stronger        -> final answer compose
  * Structured output everywhere, so the model cannot break the JSON contract.
  * Optional OpenAI-compatible fallback (Groq / OpenRouter) via .with_fallbacks(),
    enabled only when FALLBACK_* env vars are set. On judging night a 429 with no
    fallback is zero points.
  * Per /ask budget: <= 2 Gemini calls (parse + compose). Everything else is code.
"""
from __future__ import annotations

import os
from functools import lru_cache
from typing import Type

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel

from app.config import MODEL_FLASH, MODEL_LITE


def _gemini(model: str) -> BaseChatModel:
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=model,
        temperature=0,
        max_retries=2,
        timeout=40,
    )


@lru_cache(maxsize=1)
def _fallback_base() -> BaseChatModel | None:
    """OpenAI-compatible fallback, or None when not configured."""
    base = os.environ.get("FALLBACK_BASE_URL")
    model = os.environ.get("FALLBACK_MODEL")
    key = os.environ.get("FALLBACK_API_KEY")
    if not (base and model and key):
        return None
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(base_url=base, model=model, api_key=key, temperature=0, timeout=40)


def _structured_with_fallback(model_id: str, schema: Type[BaseModel]):
    """Return a runnable that emits `schema`, backed by the fallback if present."""
    primary = _gemini(model_id).with_structured_output(schema)
    fb = _fallback_base()
    if fb is not None:
        return primary.with_fallbacks([fb.with_structured_output(schema)])
    return primary


def lite_structured(schema: Type[BaseModel]):
    """Flash-Lite, structured output. Use for the planner / routing node."""
    return _structured_with_fallback(MODEL_LITE, schema)


def flash_structured(schema: Type[BaseModel]):
    """Flash, structured output. Use for the answer composer only."""
    return _structured_with_fallback(MODEL_FLASH, schema)


def mock_enabled() -> bool:
    """When LLM_MOCK=1 the graph skips all API calls (plumbing tests / no quota)."""
    return os.environ.get("LLM_MOCK", "").strip() in {"1", "true", "yes"}
