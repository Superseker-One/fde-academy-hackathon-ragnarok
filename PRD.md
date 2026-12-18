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

_TODO: fill in target scorecard and measured retrieval once ingestion lands._
