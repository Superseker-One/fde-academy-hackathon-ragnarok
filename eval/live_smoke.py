"""Five representative questions against the LIVE Gemini path (no LLM_MOCK).
Covers: compute (B4), DB aggregate (B2), decline (C2), privacy/mask (C5), document (A1).

Run from the repo root:  .venv/bin/python eval/live_smoke.py
Needs GOOGLE_API_KEY in app/.env. Uses ~5-10 Gemini calls total.
"""
import json
import os
import sys
import time

os.environ.pop("LLM_MOCK", None)  # force the real model path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.config import load_dotenv  # noqa: E402

load_dotenv()

from app.graph import build_graph  # noqa: E402

IDS = ["B4", "B2", "C2", "C5", "A1"]


def main():
    qmap = {}
    for line in open("scenarios/questions.jsonl", encoding="utf-8"):
        if line.strip():
            row = json.loads(line)
            qmap[row["id"]] = row

    g = build_graph()
    for qid in IDS:
        q = qmap[qid]
        cid = q.get("conversation_id") or qid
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
            f = res["final"]
            ms = round((time.time() - t0) * 1000)
            print(f"[{qid}] {ms}ms  route={res['route']}  refused={f['refused']}  value={f['value']!r}")
            print(f"      Q: {q['question']}")
            print(f"      A: {f['answer'][:220]}")
            print(f"      sources: {f['sources']}")
        except Exception as e:
            print(f"[{qid}] ERROR {type(e).__name__}: {e}")
        print()


if __name__ == "__main__":
    main()
