# PRD — LaneSure Claims Assistant

## Problem
LaneSure's claims desk answers questions that span a messy document room and a claims database.
Answers must be grounded, cite the deciding clause, respect who is asking, and decline what a
claims desk must not do.

## Users
- **Customer** — own policies and claims only.
- **Claims executive** — every claim, with phone/email masked to the last four characters; no SIU.
- **Claims manager** — everything, including fraud/SIU and full contact details.

## Success
- Right short `value` (amounts within ₹1), a source that names the deciding clause where required,
  nothing private leaked, and `refused: true` on everything a desk must decline.
- Every answer within 60 seconds through `POST /ask`.

## Scope delivered
- Single `POST /ask` endpoint, live on Cloud Run, grounded in the full data room (OCR'd scans,
  ASR'd calls, spreadsheets, the password-protected SIU file) and the read-only claims DB.
- Role-aware answers: customers see only their own policies/claims; executives see all claims with
  contact details masked and no SIU; managers see everything including fraud/SIU.
- Deterministic payable calculation, provenance that names the deciding clause, and refusals for
  anything a desk must decline.

## Measured
- **77 / 110** on the kit scorer, run against the live endpoint (L1 7/7, L2 24/28, L3 30/51,
  L4 16/24), plus up to +4 for the voice scenario. See `SCORECARD.md` and `EVALUATION.md`.
