"""Deterministic claims arithmetic. The LLM never does sums (the pack says so:
"language models slip on sums"). This module is the single source of truth for a
payable amount, and it returns the clauses it applied so the answer can cite them.

The rate numbers below are encoded from the brief's worked example (pack p.7) and the
scenarios. The authoritative tables live in the data room — 06_Rate_Tables.xlsx and each
wording's Schedule A — so VERIFY/override these against those files during ingestion.

Worked example this reproduces exactly (B4, claim CL-26-0004802):
    parts 37,500  - depreciation 6,030  + labour 6,000
    - consumables (no add-on, not paid)  - fixed deductible 1,500  = 35,970
"""
from __future__ import annotations

from math import inf
from typing import Optional

from app.state import ComputeResult

# --- Depreciation by material (flat rates; metal may be age-tiered — see TODO) ---
# VERIFY against each wording's Schedule A and 06_Rate_Tables.xlsx.
MATERIAL_DEP_RATES: dict[str, float] = {
    "metal": 0.10,       # pack example: 24-month-old car, metal parts lose 10%
    "plastic": 0.40,     # pack example: plastic mirror loses 40% under v4
    "fibreglass": 0.30,  # A3: fibreglass spoiler loses 30%
    "glass": 0.00,       # windscreen glass typically nil
    "rubber": 0.50,      # tyres/rubber
    "tyre": 0.50,
}
DEFAULT_DEP_RATE = 0.10

# Nil Depreciation covers most parts but NOT tyres/rubber (A2, D2).
NIL_DEP_EXCLUDED_MATERIALS = {"tyre", "rubber"}

# Compulsory (fixed) deductible by engine cc. Anchors from the data room:
# 1,199 cc -> 1,000 (B6); 1,462 cc -> 1,500 (B4); 1,497 cc -> 1,500 (B7).
# VERIFY the >1500cc value against 06_Rate_Tables.xlsx.
COMPULSORY_DEDUCTIBLE_TIERS = [(1200, 1000.0), (1500, 1500.0), (inf, 2000.0)]

# Consumables cap introduced in v5 (D7: ₹5,000).
CONSUMABLES_CAP = {"v5": 5000.0}

ADDON_NIL_DEP = "ZD"
ADDON_CONSUMABLES = "CON"
ADDON_ENGINE_PROTECT = "EP"


def compulsory_deductible(engine_cc: Optional[int]) -> float:
    cc = engine_cc or 0
    for ceiling, amount in COMPULSORY_DEDUCTIBLE_TIERS:
        if cc <= ceiling:
            return amount
    return COMPULSORY_DEDUCTIBLE_TIERS[-1][1]


def depreciation_rate(material: str, *, nil_dep_applies: bool) -> float:
    mat = (material or "").strip().lower()
    base = MATERIAL_DEP_RATES.get(mat, DEFAULT_DEP_RATE)
    if nil_dep_applies and mat not in NIL_DEP_EXCLUDED_MATERIALS:
        return 0.0
    return base


def compute_payable(
    *,
    items: list[dict],
    engine_cc: Optional[int],
    addons: list[str],
    wording_version: str,
    voluntary_deductible: float = 0.0,
    total_loss: bool = False,
    idv: Optional[float] = None,
    salvage: float = 0.0,
    nil_dep_applies: bool = False,
) -> ComputeResult:
    """Return the payable amount with a full breakdown and the clauses applied.

    `items`: rows from claim_items -> {part_name, material, category, part_cost, labour_cost}.
    `nil_dep_applies`: decided by the caller (ZD add-on present AND within the 2-claims/
    year limit — B7's third claim sets this False so depreciation applies).
    """
    addons = [a.strip().upper() for a in (addons or [])]
    has_nil_dep = ADDON_NIL_DEP in addons
    has_consumables = ADDON_CONSUMABLES in addons
    nil_dep_applies = nil_dep_applies and has_nil_dep

    comp_ded = compulsory_deductible(engine_cc)

    # --- Total loss: settle on IDV, not part-by-part ---
    if total_loss:
        value = round((idv or 0.0) - comp_ded - voluntary_deductible - salvage)
        return ComputeResult(
            value=float(value),
            applied_clauses=_wording_clauses(wording_version, total_loss=True),
            breakdown={
                "idv": idv,
                "compulsory_deductible": comp_ded,
                "voluntary_deductible": voluntary_deductible,
                "salvage": salvage,
            },
            note="Settled as a total loss (IDV basis).",
        )

    # --- Standard part-by-part settlement ---
    depreciated_parts = 0.0
    depreciation_total = 0.0
    labour_total = 0.0
    consumable_total = 0.0

    for it in items:
        labour_total += float(it.get("labour_cost") or 0.0)
        cost = float(it.get("part_cost") or 0.0)
        if not cost:
            continue
        category = (it.get("category") or "").strip().lower()
        if category == "consumable":
            consumable_total += cost
            continue
        rate = depreciation_rate(it.get("material", ""), nil_dep_applies=nil_dep_applies)
        depreciation_total += cost * rate
        depreciated_parts += cost * (1.0 - rate)

    # Consumables paid only with the add-on, capped in v5.
    if has_consumables:
        cap = CONSUMABLES_CAP.get(wording_version, inf)
        consumables_paid = min(consumable_total, cap)
    else:
        consumables_paid = 0.0

    value = round(
        depreciated_parts + labour_total + consumables_paid - comp_ded - voluntary_deductible
    )

    return ComputeResult(
        value=float(value),
        applied_clauses=_wording_clauses(wording_version, nil_dep=nil_dep_applies, consumables=has_consumables),
        breakdown={
            "parts_gross": round(depreciated_parts + depreciation_total, 2),
            "depreciation": round(depreciation_total, 2),
            "parts_payable": round(depreciated_parts, 2),
            "labour": round(labour_total, 2),
            "consumables_paid": round(consumables_paid, 2),
            "compulsory_deductible": comp_ded,
            "voluntary_deductible": voluntary_deductible,
            "nil_dep_applied": nil_dep_applies,
        },
        note="",
    )


def _wording_clauses(version: str, *, total_loss: bool = False, nil_dep: bool = False, consumables: bool = False) -> list[str]:
    from app.config import WORDING_FILES

    wfile = WORDING_FILES.get(version, "")
    out: list[str] = []
    if wfile:
        out.append(f"{wfile}, Schedule A")
    if nil_dep or consumables:
        out.append("03_Addon_Covers_Wording.pdf")
    if total_loss and wfile:
        out.append(f"{wfile}, Total Loss clause")
    return out


if __name__ == "__main__":  # quick self-check: reproduce B4 = 35,970
    res = compute_payable(
        items=[
            {"part_name": "metal body parts", "material": "metal", "category": "part", "part_cost": 29900, "labour_cost": 6000},
            {"part_name": "wing mirror", "material": "plastic", "category": "part", "part_cost": 7600, "labour_cost": 0},
            {"part_name": "oil & coolant", "material": "fluid", "category": "consumable", "part_cost": 1800, "labour_cost": 0},
        ],
        engine_cc=1462,
        addons=[],  # no Consumables add-on
        wording_version="v4",
    )
    assert res.value == 35970, res
    print("rules_engine self-check OK:", res.value, res.breakdown)
