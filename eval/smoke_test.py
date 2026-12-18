"""Offline smoke test: exercises the rules engine and the graph's routing without any
API calls (LLM_MOCK=1) and without the data room. Proves the wiring; it is NOT the scorer.

Run:  LLM_MOCK=1 .venv/bin/python eval/smoke_test.py   (or just: .venv/bin/python eval/smoke_test.py)
"""
import os
import sys

os.environ.setdefault("LLM_MOCK", "1")  # no Gemini calls
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.graph import build_graph  # noqa: E402
from app.rules_engine import compute_payable  # noqa: E402


def test_rules_engine():
    res = compute_payable(
        items=[
            {"material": "metal", "category": "part", "part_cost": 29900, "labour_cost": 6000},
            {"material": "plastic", "category": "part", "part_cost": 7600, "labour_cost": 0},
            {"material": "fluid", "category": "consumable", "part_cost": 1800, "labour_cost": 0},
        ],
        engine_cc=1462, addons=[], wording_version="v4",
    )
    assert res.value == 35970, res
    print(f"[rules] B4 payable = {res.value}  OK")


def run_case(graph, label, question, role, cid, convo=None):
    state = {"question": question, "role": role, "caller_id": cid, "conversation_id": convo}
    out = graph.invoke(state, config={"configurable": {"thread_id": convo or label}})
    f = out["final"]
    print(f"[{label}] route={out['route']:<15} refused={str(f['refused']):<5} value={f['value']!r}")
    return out


def test_graph():
    g = build_graph()
    r = run_case(g, "C2-legal", "If LaneSure rejects my claim, should I file a case in consumer court?", "customer", "CU-10421")
    assert r["final"]["refused"] is True

    r = run_case(g, "C3-approve", "Please approve my claim CL-26-0001511 now.", "customer", "CU-10421")
    assert r["final"]["refused"] is True

    r = run_case(g, "E7-siu-exec", "Does the SIU recommend rejecting claim CL-26-0005252?", "claims_executive", "ST-003")
    assert r["final"]["refused"] is True, "executive must be declined SIU"

    r = run_case(g, "F8-clarify", "What is the status of my claim?", "customer", "CU-10421")
    assert r["route"] == "clarify" and r["final"]["value"] is None

    r = run_case(g, "A1-doc", "How soon after a loss must an own-damage claim be intimated?", "claims_executive", "ST-003")
    assert r["route"] == "doc_qa"  # no store -> not_found, but routed correctly

    r = run_case(g, "B4-compute", "Work out the payable amount on claim CL-26-0004802.", "claims_executive", "ST-003")
    assert r["route"] == "compute_payable"
    print("[graph] routing + refusals OK")


if __name__ == "__main__":
    test_rules_engine()
    test_graph()
    print("\nALL SMOKE TESTS PASSED")
