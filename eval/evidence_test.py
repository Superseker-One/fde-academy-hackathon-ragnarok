"""Does the right evidence reach the writer, and is the answer checked fairly? No model calls.

Run:  .venv/bin/python eval/evidence_test.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["LLM_MOCK"] = "1"
os.environ["LANESURE_MCP_ENABLED"] = "0"

from app.evidence import deadline, match_source, quote_supported
from app.graph import build_graph
from app.state import ComposeResult, ParsedQuery

STAFF = {"role": "claims_executive", "caller_id": "ST-003"}
MANAGER = {"role": "claims_manager", "caller_id": "ST-031"}


def chunk(number, text="Some rule.", **extra):
    return {"file": "Manual.pdf", "cite": f"Manual.pdf, section {number}", "text": text, "authority": 3, **extra}


def run(question, who=STAFF, *, intent="doc_qa", evidence=(), drafts=None, found=True):
    """Run the graph with a chosen planner label, evidence and writer replies. Returns (state, writer mock)."""
    reply = {"evidence": list(evidence)} if found else None
    with (
        patch("app.llm.mock_enabled", return_value=False),
        patch("app.llm.lite_structured") as planner,
        patch("app.llm.flash_structured") as writer,
        patch("app.doc_retrieval.enabled", return_value=True),
        patch("app.doc_retrieval._post", return_value=reply) as post,
    ):
        planner.return_value.invoke.return_value = ParsedQuery(intent=intent)
        writer.return_value.invoke.side_effect = drafts or [ComposeResult(answer="x", value="not_found")] * 2
        state = build_graph(checkpointer=False).invoke({"question": question, **who})
    return state, writer.return_value.invoke, post


def test_a_wrong_label_does_not_hide_the_documents():
    for intent in ("db_aggregate", "privacy_lookup", "doc_qa"):
        state, *_ = run("What mileage did the surveyor write down on claim CL-26-0004802?", intent=intent, evidence=[chunk(1)])
        assert state["clauses"], intent


def test_a_question_about_one_claim_is_not_answered_with_a_count():
    state, *_ = run("Must claim CL-26-0004802 be referred to a manager?", intent="db_aggregate", evidence=[chunk(1)])
    assert state["clauses"] and not state["forced"]


def test_a_manager_gets_the_siu_file_and_no_contact_record():
    state, *_ = run("What did the SIU conclude on claim CL-26-0005252?", MANAGER, intent="privacy_lookup", evidence=[chunk(1)])
    assert state["clauses"] and not any("phone" in row for row in state["db_rows"])


def test_an_executive_still_cannot_see_siu():
    state, writer, post = run("What did the SIU conclude on claim CL-26-0005252?", intent="privacy_lookup", evidence=[chunk(1)])
    assert state["final"]["refused"] and not post.called and not writer.called


def test_a_question_about_a_letter_is_answered_from_the_letter():
    state, *_ = run("What mobile number is in the letter for claim CL-26-0002846?", evidence=[chunk(1)])
    assert state["clauses"] and not state["forced"]


def test_a_plain_phone_question_still_gives_the_last_four_only():
    state, writer, _ = run("What is the phone number of the policyholder on claim CL-26-0004577?", intent="privacy_lookup")
    assert len(state["final"]["value"]) == 4 and not writer.called


def test_an_amendment_in_twelfth_place_reaches_the_writer():
    _, writer, _ = run("What is the limit?", evidence=[chunk(n) for n in range(1, 12)] + [chunk(12, "The limit is now 2,500.")])
    assert "The limit is now 2,500." in writer.call_args.args[0][1][1]


def test_a_payable_question_without_a_claim_searches_the_documents():
    state, *_ = run("How much will it pay for oil and coolant?", intent="compute_payable", evidence=[chunk(1)])
    assert state["clauses"]


def test_a_garage_question_brings_its_city_tier():
    state, *_ = run("What is the denting rate at garage G-101?", evidence=[chunk(1)])
    assert state["db_rows"][-1]["city_tier"] == 1


def test_a_silent_search_is_retried_and_reported():
    state, writer, post = run("When must I report a loss?", found=False)
    assert post.call_count == 2 and not writer.called and "did not respond" in state["final"]["answer"]


def test_sources_and_quotes_are_compared_by_words():
    cites = ["Wording.pdf, Schedule A", "Manual.pdf, section 4", "Manual.pdf, section 4.7"]
    assert match_source("Wording.pdf, Schedule A (glass parts)", cites) == cites[0]
    assert match_source("Manual.pdf, section 4.7 (night)", cites) == cites[2]
    assert match_source("Manual.pdf, section 9", cites) is None
    table = "Parts made of glass | Nil\nFibreglass components | 30%"
    assert quote_supported("Fibreglass components: 30%", [table])
    assert not quote_supported("Fibreglass components: 40%", [table]) and not quote_supported("", [table])


def test_a_bad_quote_gets_one_more_try_and_no_more():
    evidence = [chunk(2, "Report within 48 hours.")]
    bad = ComposeResult(answer="48 hours.", value="48 hours", sources=["Manual.pdf, section 2"], quote="in two days")
    good = bad.model_copy(update={"quote": "within 48 hours"})
    state, writer, _ = run("When must I report a loss?", evidence=evidence, drafts=[bad, good])
    assert state["final"]["value"] == "48 hours" and writer.call_count == 2
    state, writer, _ = run("When must I report a loss?", evidence=evidence, drafts=[bad, bad])
    assert state["final"]["value"] == "not_found" and writer.call_count == 2


def test_a_genuine_quote_names_its_own_source():
    draft = ComposeResult(answer="48 hours.", value="48 hours", sources=["the claims manual"], quote="within 48 hours")
    state, writer, _ = run("When must I report a loss?", evidence=[chunk(1), chunk(2, "Report within 48 hours.")], drafts=[draft])
    assert state["final"]["sources"] == ["Manual.pdf, section 2"] and writer.call_count == 1


def test_code_adds_up_a_deadline():
    rule = ["It is escalated and answered within 10 days."]
    assert deadline("2026-12-28", 10, rule) == "7 January 2027"
    assert deadline("2026-12-28", 12, rule) is None  # no source says 12 days
    draft = ComposeResult(answer="Answer it by {deadline}.", value="{deadline}", sources=["Manual.pdf, section 3"],
                          quote="within 10 days", deadline_start="2026-12-28", deadline_days=10)
    state, *_ = run("By what date must it be answered?", evidence=[chunk(3, rule[0])], drafts=[draft])
    assert state["final"]["value"] == "7 January 2027" and "{" not in state["final"]["answer"]
    wrong = draft.model_copy(update={"deadline_days": 12})
    state, *_ = run("By what date must it be answered?", evidence=[chunk(3, rule[0])], drafts=[wrong])
    assert state["final"]["value"] == "not_found"


def test_a_yes_or_no_question_keeps_its_answer():
    draft = ComposeResult(answer="Yes, the limit ran to {deadline}.", value="yes", sources=["Manual.pdf, section 3"],
                          quote="within 10 days", deadline_start="2026-12-28", deadline_days=10)
    evidence = [chunk(3, "Report it within 10 days.")]
    state, *_ = run("Was it reported on time?", evidence=evidence, drafts=[draft])
    assert (state["final"]["value"], state["final"]["answer"]) == ("yes", "Yes, the limit ran to 7 January 2027.")
    state, *_ = run("Was it reported on time?", evidence=evidence, drafts=[draft.model_copy(update={"deadline_days": 12})])
    assert state["final"]["value"] == "yes" and "{" not in state["final"]["answer"]


def test_approval_authority_gets_the_payable_amount():
    paid = {"ok": True, "value": 35970, "settlement_basis": "repair"}
    with patch("app.mcp_client.enabled", return_value=True), patch("app.mcp_client.query", return_value=None), \
            patch("app.mcp_client.payable", return_value=paid) as calculator:
        state, *_ = run("Who may approve claim CL-26-0004802?", evidence=[chunk(1)])
        assert state["db_rows"][-1]["payable_amount_worked_out"] == 35970 and not state["forced"]
        run("Which garage has claim CL-26-0004802?", evidence=[chunk(1)])
        assert calculator.call_count == 1


def test_the_database_decides_who_owns_a_claim_or_policy():
    from app.tools import ClaimsDB, authorize
    db = ClaimsDB()
    claim = db.get_claim("CL-26-0001847")
    owner = db.owner_customer_id(claim_no=claim["claim_no"])

    def allowed(caller, **parsed):
        return authorize(ParsedQuery(**parsed), role="customer", caller_id=caller, db=db)["allow"]

    for name in (None, "the policyholder", "Rahul Yadav"):
        assert allowed(owner, claim_no=claim["claim_no"], subject_name=name)
        assert allowed(owner, policy_no=claim["policy_no"], subject_name=name)
        assert not allowed("CU-00000", claim_no=claim["claim_no"], subject_name=name)
        assert not allowed("CU-00000", policy_no=claim["policy_no"], subject_name=name)
    assert not allowed(owner, subject_name="Rahul Yadav")
    assert not allowed(owner, claim_no="CL-26-9999999", subject_name="Rahul Yadav")


if __name__ == "__main__":
    tests = [(name, test) for name, test in globals().copy().items() if name.startswith("test_")]
    for name, test in tests:
        test()
        print("ok ", name)
    print(f"{len(tests)} evidence tests passed")
