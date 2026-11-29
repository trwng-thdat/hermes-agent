"""Receipts that tell the agent the truth: text errors are failures, corrected retries are done.

A wrong receipt makes the agent report a wrong outcome: an MCP server that writes "403: Forbidden"
as normal text (no ``isError``) used to read as an authoritative success, and a write retried
with a corrected field stayed FAILED for the rest of the turn.
"""
import json
from types import SimpleNamespace

import pytest

from agent.execution_ledger import (
    FAILED, SUCCEEDED, UNKNOWN, after_execute, args_target, classify, summarize,
)

UPDATE = "mcp__helpdesk__update_deal"


def _text(text):
    return json.dumps({"result": text})


def _body(body):
    return json.dumps({"result": json.dumps(body)})


def _err(text):
    return json.dumps({"error": text})


def _receipts(calls):
    agent = SimpleNamespace(_current_turn_id="t1")
    for i, (args, result) in enumerate(calls):
        after_execute(agent, UPDATE, args, f"c{i}", result)
    return agent._execution_ledger.receipts


# -- F4: an error written as text -----------------------------------------------------------------

@pytest.mark.parametrize("text, status", [
    ("403: Forbidden", FAILED),
    ("404 Not Found", FAILED),
    ("422 - field stage is invalid", FAILED),
    ("500: Internal Server Error", UNKNOWN),
    ("503 Service Unavailable", UNKNOWN),
    ("Error: deal not found", FAILED),
    ("Error: request timed out", UNKNOWN),
    ("Traceback (most recent call last): ...", FAILED),
])
def test_an_error_written_as_text_is_not_a_success(text, status):
    got, verified, _evidence, error = classify(UPDATE, _text(text), {"dealId": "1"})
    assert got == status
    assert verified is False            # read off prose, never authoritative
    assert error == text


@pytest.mark.parametrize("text", [
    "Updated 500 contacts",             # a number in a success message
    "Deal moved to stage won",
    "OK",
    "404 deals exported",               # a code then a lowercase word: a count, not a status line
])
def test_ordinary_text_results_stay_successes(text):
    assert classify(UPDATE, _text(text), {})[0] == SUCCEEDED


def test_json_bodies_are_still_read_as_bodies():
    assert classify(UPDATE, _body({"statusCode": 403, "message": "Forbidden"}), {})[0] == FAILED
    assert classify(UPDATE, _body({"id": "1", "stage": "won"}), {"dealId": "1", "stage": "won"})[0] == SUCCEEDED


# -- F1: a corrected retry resolves the failure ---------------------------------------------------

def test_target_names_the_record():
    assert args_target({"dealId": "105", "stage": "won"}) == "dealId=105"
    assert args_target({"customer_id": "c1", "tagID": "vip"}) == "customer_id=c1 tagID=vip"
    assert args_target({"to": ["a@b.c", "d@e.f"], "subject": "x"}) == "to=a@b.c,d@e.f"
    assert args_target({"stage": "won"}) == ""


def test_a_retry_with_a_corrected_field_is_done():
    state = summarize(_receipts([
        ({"dealId": "104", "stag": "won"}, _err("400: unknown field stag")),
        ({"dealId": "104", "stage": "won"}, _body({"id": "104", "stage": "won"})),
    ]))
    assert [r.target for r in state[SUCCEEDED]] == ["dealId=104"]
    assert state[FAILED] == []


def test_an_unknown_write_later_confirmed_is_done():
    state = summarize(_receipts([
        ({"dealId": "104", "stage": "won"}, _err("MCP call timed out after 60s")),
        ({"dealId": "104", "stage": "won", "note": "retry"}, _body({"id": "104", "stage": "won"})),
    ]))
    assert state[UNKNOWN] == [] and len(state[SUCCEEDED]) == 1


def test_a_success_on_other_fields_does_not_hide_a_failure():
    # amount was refused (not a malformed call); setting the stage later does not fix the amount.
    state = summarize(_receipts([
        ({"dealId": "105", "amount": 900}, _err("403: Forbidden")),
        ({"dealId": "105", "stage": "won"}, _body({"id": "105", "stage": "won"})),
    ]))
    assert [r.fields for r in state[FAILED]] == ["amount"]


def test_another_record_succeeding_does_not_resolve_it():
    state = summarize(_receipts([
        ({"dealId": "105", "stage": "won"}, _err("403: Forbidden")),
        ({"dealId": "104", "stage": "won"}, _body({"id": "104", "stage": "won"})),
    ]))
    assert [r.target for r in state[FAILED]] == ["dealId=105"]


def test_a_success_before_the_failure_does_not_resolve_it():
    state = summarize(_receipts([
        ({"dealId": "105", "stage": "won"}, _body({"id": "105", "stage": "won"})),
        ({"dealId": "105", "stage": "lost"}, _err("409: deal is locked")),
    ]))
    assert [r.target for r in state[FAILED]] == ["dealId=105"]


def test_calls_without_a_target_are_never_resolved():
    state = summarize(_receipts([
        ({"stage": "won"}, _err("400: missing dealId")),
        ({"stage": "won", "pipeline": "x"}, _body({"ok": True})),
    ]))
    assert len(state[FAILED]) == 1


def test_fields_stay_out_of_the_receipt_the_model_reads():
    agent = SimpleNamespace(_current_turn_id="t1")
    out = after_execute(agent, UPDATE, {"dealId": "1", "stage": "won"}, "c1", _body({"id": "1", "stage": "won"}))
    receipt = json.loads(out)["_receipt"]
    assert receipt["target"] == "dealId=1"
    assert "fields" not in receipt
