"""Write the LaneSure MCP server's token->principal map.

Staff get one canonical token per role; every customer in the DB gets a token keyed
to their customer_id, so the server's customer row-scoping works for any real caller
(not just the scenario ids). Run before launching the server:

    .venv/bin/python tools/provision_mcp_tokens.py .mcp_tokens.json
"""

import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.mcp_identity import STAFF_ID, token_for  # noqa: E402

DB = Path(__file__).resolve().parents[1] / "data" / "database" / "lanesure_claims.db"


def main(out_path: str) -> None:
    tokens: dict[str, dict] = {
        token_for("claims_executive", STAFF_ID): {"id": STAFF_ID, "role": "claims_executive"},
        token_for("claims_manager", STAFF_ID): {"id": STAFF_ID, "role": "claims_manager"},
    }
    conn = sqlite3.connect(DB)
    try:
        for (cid,) in conn.execute("SELECT customer_id FROM customers"):
            tokens[token_for("customer", cid)] = {"id": cid, "role": "customer"}
    finally:
        conn.close()
    Path(out_path).write_text(json.dumps(tokens, indent=2))
    print(f"wrote {len(tokens)} tokens to {out_path}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".mcp_tokens.json")
