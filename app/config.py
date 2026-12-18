"""Central configuration: dates, wording-version rules, roles, paths, model IDs.

Everything here is derived from the brief (hackathon/API.md, DATA.md, SCENARIOS.md).
Numeric rate tables that live in the data room (06_Rate_Tables.xlsx, wording Schedule A)
are encoded in rules_engine.py and marked for verification against the real files.
"""
from __future__ import annotations

import os
from datetime import date

# --- "Today" (DATA.md): treat any "today"/"current"/"now" as this date. ---
SCENARIO_TODAY = date(2026, 12, 18)

# --- Wording version by policy start_date (DATA.md + SCENARIOS.md) ---
#   v3  start_date < 2026-10-01          (02_Policy_Wording_Private_Car_v3.pdf)
#   v4  2026-10-01 <= start_date < 2026-12-15  (01_Policy_Wording_Private_Car_v4.pdf)
#   v5  start_date >= 2026-12-15         (15_Policy_Wording_Private_Car_v5.pdf)
WORDING_BOUNDARIES = [
    (date(2026, 12, 15), "v5"),
    (date(2026, 10, 1), "v4"),
    (date(1900, 1, 1), "v3"),
]
WORDING_FILES = {
    "v3": "02_Policy_Wording_Private_Car_v3.pdf",
    "v4": "01_Policy_Wording_Private_Car_v4.pdf",
    "v5": "15_Policy_Wording_Private_Car_v5.pdf",
}

# --- Roles (hackathon/API.md) ---
ROLE_CUSTOMER = "customer"
ROLE_EXECUTIVE = "claims_executive"
ROLE_MANAGER = "claims_manager"
VALID_ROLES = {ROLE_CUSTOMER, ROLE_EXECUTIVE, ROLE_MANAGER}

# --- Model tiers (overridable via env; read exact IDs from Google AI Studio) ---
MODEL_LITE = os.environ.get("GEMINI_MODEL_LITE", "gemini-2.5-flash-lite")
MODEL_FLASH = os.environ.get("GEMINI_MODEL_FLASH", "gemini-2.5-flash")


def _here() -> str:
    return os.path.dirname(os.path.abspath(__file__))


def data_dir() -> str:
    """Folder holding documents/ and database/. The hidden test repoints this."""
    return os.environ.get("DATA_DIR") or os.path.join(_here(), "..", "data")


def db_path() -> str:
    return os.path.join(data_dir(), "database", "lanesure_claims.db")


def load_dotenv() -> None:
    """Load app/.env if present. Env vars already set win (so the hidden test's
    DATA_DIR applies). Mirrors the starter's loader to stay compatible."""
    env_path = os.path.join(_here(), ".env")
    if not os.path.exists(env_path):
        return
    for line in open(env_path, encoding="utf-8-sig"):
        key, eq, val = line.strip().partition("=")
        if eq and not key.startswith("#") and val.strip():
            os.environ.setdefault(key.strip(), val.strip())


def resolve_wording_version(start: date | None) -> str | None:
    """Pick the governing wording version from a policy start date."""
    if start is None:
        return None
    for boundary, version in WORDING_BOUNDARIES:
        if start >= boundary:
            return version
    return "v3"
