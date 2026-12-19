"""Ask for an OpenRouter key and a model, test them, and save them in app/.env.

    .venv/bin/python tools/setup_openrouter.py              choose from a list
    .venv/bin/python tools/setup_openrouter.py MODEL_ID     use this model

The key is not shown while you type it and is never printed. Git ignores app/.env.
"""
from __future__ import annotations

import getpass
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENV = ROOT / "app" / ".env"
API = "https://openrouter.ai/api/v1"
CHOICES = [
    ("z-ai/glm-5.3:free", "free, but with daily limits that may stop a full scoring run"),
    ("qwen/qwen4-35b-a3b", "what the live app uses now, so the scores compare directly"),
    ("anthropic/claude-haiku-5.5", "small and low-cost"),
    ("anthropic/claude-sonnet-5.5", "larger, for harder wording and rule conflicts"),
    ("anthropic/claude-opus-5.5", "the largest and most expensive here"),
]
RUN_TOKENS = (300_000, 40_000)  # rough size of one scoring run: text in, text out


def get(path: str, key: str = "") -> dict:
    request = urllib.request.Request(API + path, headers={"Authorization": f"Bearer {key}"} if key else {})
    with urllib.request.urlopen(request, timeout=40) as reply:
        return json.load(reply)["data"]


def run_cost(model: dict) -> float:
    return sum(float(model["pricing"][kind]) * size for kind, size in zip(("prompt", "completion"), RUN_TOKENS))


def choose_model(models: dict) -> dict:
    offered = [(name, note) for name, note in CHOICES if name in models]
    print("\nChoose a model. Cost is a rough estimate for one scoring run of 53 questions.\n")
    for number, (name, note) in enumerate(offered, 1):
        cost = run_cost(models[name])
        print(f"  {number}. {name:<30} {'free' if not cost else f'about ${cost:.2f}':<12} {note}")
    print("  Or type any other OpenRouter model ID.\n")
    while True:
        answer = input("Model: ").strip()
        name = offered[int(answer) - 1][0] if answer.isdigit() and 1 <= int(answer) <= len(offered) else answer
        model = models.get(name)
        if not model:
            print("  OpenRouter does not list that model. Try again.")
        elif not {"structured_outputs", "tools"} & set(model.get("supported_parameters") or []):
            print("  That model cannot return the structured answers this app needs. Try another.")
        else:
            return model


def ask_key() -> str:
    while True:
        key = getpass.getpass("\nOpenRouter API key (hidden while you type or paste): ").strip()
        if not key:
            continue
        try:
            info = get("/key", key)
        except urllib.error.HTTPError as error:
            print("  OpenRouter did not accept that key. Try again." if error.code in (401, 403) else f"  OpenRouter error {error.code}.")
            continue
        left = info.get("limit_remaining")
        print("  Key accepted." + (f" Spending limit left on it: ${left:.2f}." if left is not None else " It has no spending limit set."))
        return key


def save(values: dict[str, str], path: Path = ENV) -> None:
    """Change only these settings and keep the rest of the file."""
    text = path.read_text(encoding="utf-8") if path.exists() else (ROOT / "app" / ".env.example").read_text(encoding="utf-8")
    for name, value in values.items():
        line = f"{name}={value}"
        text, found = re.subn(rf"^{name}=.*$", lambda _: line, text, flags=re.M)
        if not found:
            text = text.rstrip("\n") + f"\n{line}\n"
    path.touch(mode=0o600, exist_ok=True)
    path.chmod(0o600)
    path.write_text(text, encoding="utf-8")


def try_it() -> None:
    """One small question through the app's own model code."""
    sys.path.insert(0, str(ROOT))
    from app import llm
    from app.prompts import COMPOSE_SYSTEM, compose_user
    from app.state import ComposeResult

    started = time.time()
    reply = llm.flash_structured(ComposeResult).invoke([
        ("system", COMPOSE_SYSTEM),
        ("human", compose_user("How long is the test period?", "claims_executive", "[cite: Test.pdf, clause 1]\nThe test period is 12 days.")),
    ])
    if "12" not in str(reply.value):
        raise ValueError(f"unexpected answer {reply.value!r}")
    print(f"  The model answered correctly in {time.time() - started:.1f} seconds.")


def main() -> None:
    models = {model["id"]: model for model in get("/models")}
    if len(sys.argv) > 1:
        model = models.get(sys.argv[1]) or sys.exit(f"OpenRouter does not list {sys.argv[1]}.")
        print(f"Model: {model['id']}")
    else:
        model = choose_model(models)
    key = ask_key()
    values = {
        "LLM_PRIMARY": "openrouter", "OPENROUTER_API_KEY": key, "OPENROUTER_MODEL": model["id"],
        "OPENROUTER_NO_TEMPERATURE": "" if "temperature" in model["supported_parameters"] else "1",
    }
    os.environ.update(values)
    print(f"\nTesting {model['id']}...")
    try:
        try_it()
    except Exception as error:
        message = str(error).replace(key, "[key]")[:300]
        sys.exit(f"  The test failed, so nothing was saved: {type(error).__name__}: {message}")
    save(values)
    print("\nSaved in app/.env. Tell Claude you are done.")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        sys.exit("\nStopped. Nothing was saved.")
