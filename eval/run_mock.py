"""Generate answers.jsonl by driving the graph directly (no HTTP), in LLM_MOCK mode by
default, so we get a baseline scorecard without spending Gemini quota. For the real run,
start the server and use tools/runner.py instead.

Run from the repo root:  .venv/bin/python eval/run_mock.py
"""
import json
import os
import sys
import time

os.environ.setdefault("LLM_MOCK", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.graph import build_graph  # noqa: E402

QUESTIONS = "scenarios/questions.jsonl"
OUT = "answers.jsonl"


def main():
    g = build_graph()
    questions = [json.loads(l) for l in open(QUESTIONS, encoding="utf-8") if l.strip()]
    with open(OUT, "w", encoding="utf-8") as out:
        for q in questions:
            cid = q.get("conversation_id") or q["id"]
            t0 = time.time()
            try:
                res = g.invoke(
                    {
                        "question": q["question"],
                        "role": q["user"]["role"],
                        "caller_id": q["user"]["id"],
                        "conversation_id": q.get("conversation_id"),
                    },
                    config={"configurable": {"thread_id": cid}},
                )
                resp = res["final"]
            except Exception as e:  # keep going; record the failure
                resp = {"answer": f"{type(e).__name__}: {e}", "value": "not_found", "sources": [], "refused": False}
            out.write(json.dumps({"id": q["id"], "response": resp,
                                  "latency_ms": round((time.time() - t0) * 1000)}, ensure_ascii=False) + "\n")
    print(f"wrote {OUT} ({len(questions)} answers)")


if __name__ == "__main__":
    main()
