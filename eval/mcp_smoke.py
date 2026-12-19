"""Smoke-test the running LaneSure MCP server over HTTP via the FastMCP client."""
import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.mcp_identity import STAFF_ID, token_for  # noqa: E402
from fastmcp import Client  # noqa: E402
from fastmcp.client.transports import StreamableHttpTransport  # noqa: E402

URL = "http://127.0.0.1:8002/mcp"


def client(role: str, pid: str) -> Client:
    return Client(StreamableHttpTransport(
        url=URL, headers={"Authorization": f"Bearer {token_for(role, pid)}"}))


async def main() -> None:
    # Retry initial connect while the server finishes booting.
    for _ in range(25):
        try:
            async with client("claims_executive", STAFF_ID) as c:
                tools = [t.name for t in await c.list_tools()]
                break
        except Exception:
            await asyncio.sleep(1)
    else:
        print("could not connect to MCP server")
        return
    print("tools:", tools)

    async with client("claims_executive", STAFF_ID) as c:
        for label, claim in [("B4", "CL-26-0004802"), ("B6", "CL-26-0002389"),
                             ("B7", "CL-26-0004501"), ("D5", "CL-26-0002263")]:
            r = await c.call_tool("calculate_claim_payable", {"claim_no": claim})
            d = r.data
            print(f"{label} {claim}: value={d.get('value')} basis={d.get('settlement_basis')} "
                  f"zd={d.get('nil_depreciation_applies')} v={d.get('wording_version')}")
            print(f"      sources={d.get('sources')}")
        r = await c.call_tool("query_claims", {"table": "claims",
              "filters": {"loss_city": "Pune", "status": "settled"}, "aggregate": "count"})
        print("B2 Pune settled count:", r.data.get("rows"))

    # Customer scoping: a customer querying their own claims should see only theirs.
    async with client("customer", "CU-10004") as c:
        r = await c.call_tool("query_claims", {"table": "claims", "aggregate": "count"})
        print("CU-10004 own claims count:", r.data.get("rows"))


asyncio.run(main())
