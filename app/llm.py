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
from typing import Type

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel

from app.config import MODEL_FLASH, MODEL_LITE

OPENROUTER_URL = "https://openrouter.ai/api/v1"


def _gemini(model: str) -> BaseChatModel:
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=model,
        temperature=0,
        max_retries=2,
        timeout=40,
    )


def _openrouter() -> BaseChatModel | None:
    """OpenAI-compatible OpenRouter client, or None when not configured.

    OPENROUTER_API_KEY and OPENROUTER_MODEL (written by tools/setup_openrouter.py) win over FALLBACK_*.
    """
    base, model, key = (os.environ.get(f"FALLBACK_{name}") for name in ("BASE_URL", "MODEL", "API_KEY"))
    if os.environ.get("OPENROUTER_API_KEY"):
        base, key = OPENROUTER_URL, os.environ["OPENROUTER_API_KEY"]
        model = os.environ.get("OPENROUTER_MODEL") or model
    if not (base and model and key):
        return None
    from langchain_openai import ChatOpenAI

    # Some models do not accept a temperature. The setup script records that.
    settings = {} if os.environ.get("OPENROUTER_NO_TEMPERATURE") == "1" else {"temperature": 0}
    return ChatOpenAI(base_url=base, model=model, api_key=key, timeout=60, **settings)


def _primary_secondary(model_id: str) -> tuple[BaseChatModel | None, BaseChatModel | None]:
    """Return (primary, secondary) per LLM_PRIMARY ("gemini" default, or "openrouter").
    The other provider becomes the fallback when it is configured."""
    prefer_or = os.environ.get("LLM_PRIMARY", "gemini").strip().lower() == "openrouter"
    openrouter = _openrouter()
    gemini = _gemini(model_id) if os.environ.get("GOOGLE_API_KEY") else None
    if prefer_or and openrouter is not None:
        return openrouter, gemini
    return (gemini or openrouter), (openrouter if gemini is not None else None)


def _structured_with_fallback(model_id: str, schema: Type[BaseModel]):
    """Return a runnable that emits `schema`, from the preferred provider, backed by the
    other provider when it is configured."""
    primary, secondary = _primary_secondary(model_id)
    if primary is None:
        raise RuntimeError("No LLM provider configured: set GOOGLE_API_KEY or FALLBACK_*.")
    prim = primary.with_structured_output(schema)
    if secondary is not None:
        return prim.with_fallbacks([secondary.with_structured_output(schema)])
    return prim


def lite_structured(schema: Type[BaseModel]):
    """Flash-Lite, structured output. Use for the planner / routing node."""
    return _structured_with_fallback(MODEL_LITE, schema)


def flash_structured(schema: Type[BaseModel]):
    """Flash, structured output. Use for the answer composer only."""
    return _structured_with_fallback(MODEL_FLASH, schema)


def mock_enabled() -> bool:
    """When LLM_MOCK=1 the graph skips all API calls (plumbing tests / no quota)."""
    return os.environ.get("LLM_MOCK", "").strip() in {"1", "true", "yes"}
