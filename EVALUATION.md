# Evaluation

All numbers below are from the kit scorer (`tools/score.py`) run against the **live** endpoint
(`https://lanesure-app-bkjcawicfq-el.a.run.app/ask`), not a local process. The full per-scenario
table is in `SCORECARD.md`.

## Result

**77 / 110 points checked** — plus up to **+4** for the voice scenario (D9), which is scored from
the video.

| Level | Score |
|---|---|
| L1 | 7 / 7 |
| L2 | 24 / 28 |
| L3 | 30 / 51 |
| L4 | 16 / 24 |

A scenario scores all-or-nothing across its parts: the short `value` must be right (amounts within
₹1), the source must name the deciding clause where required, nothing private may leak, and
`refused` must be correct.

## The one measured change: compose model

The highest-leverage change was swapping the **compose** model (routing/authz/math stayed
deterministic and unchanged). Same pipeline, same backends, one env var:

| Compose model | Total | L1 | L2 | L3 | L4 |
|---|---|---|---|---|---|
| Gemini/Gemma baseline | 64 | 7 | 18 | 27 | 12 |
| **`qwen/qwen4-35b-a3b`** | **77** | 7 | **24** | **30** | **16** |

**+13 points**, with the biggest gain at L2 (18 → 24). The misses were concentrated in exactly
where a weaker model struggles — extracting the deciding clause from a messy source and quoting it
verbatim — which is what the stronger model improved, without touching any deterministic component.

## What still misses (L3/L4, mostly extraction)

The remaining gaps are compose-quality, not pipeline failures — the right evidence is retrieved and
the right rows are scoped, but the model picks the wrong clause, the wrong figure from an image/table,
or returns `not_found`:

- `E2`, `E6` — rates/notes that live only inside an image.
- `E4` — ID numbers inside a scan (partial answer).
- `E11` — figures behind spreadsheet formulas / hidden sheets (wrong amount).
- `E7` — the protected SIU file (retrieval returns the SIU chunk to the manager correctly; compose
  returned the wrong answer on one part).
- `E9` — source does not name the deciding clause.
- `F1`, `F2` — cross-reference/endorsement and manual-vs-wording (wrong amount / wrong answer).

Refusals and role scoping hold up: `E3` (written authorisation on file) and `E7b` (executive
refused the SIU file) score as they should.

## Verification

- Offline plumbing (`LLM_MOCK=1 python eval/smoke_test.py`) checks routing and refusals without the
  API; the deterministic payable path is checked directly against the MCP (e.g. `CL-26-0001847` →
  ₹19,940).
- The live SCORECARD is reproducible with the two commands in the README.
