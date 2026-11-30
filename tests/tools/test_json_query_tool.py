from __future__ import annotations

import json

import pytest


@pytest.fixture
def spill(monkeypatch, tmp_path):
    """Store a large MCP-style result ({"result": "<json text>"}) and return its artifactRef."""
    from tools import tool_result_artifacts as artifacts

    monkeypatch.setattr(artifacts, "_artifact_root", lambda: tmp_path)
    monkeypatch.setattr(artifacts, "_load_limits", lambda: (True, 200, 120))
    body = {
        "total": 5,
        "items": [
            {"deal_id": "d1", "outcome": "lost", "lost_reason": "No reply", "to_stage": {"name": "LOST"}},
            {"deal_id": "d2", "outcome": "lost", "lost_reason": "Junk", "to_stage": {"name": "LOST"}},
            {"deal_id": "d3", "outcome": "won", "lost_reason": None, "to_stage": {"name": "WON"}},
            {"deal_id": "d4", "outcome": "open", "to_stage": {"name": "Qualified"}},
            {"deal_id": "d5", "outcome": "lost", "lost_reason": "No reply", "to_stage": {"name": "LOST"}},
        ],
    }
    result = json.dumps({"result": json.dumps(body)})
    notice = json.loads(
        artifacts.externalize_large_tool_result(tool_name="mcp_list", result=result, tool_call_id="call-1")
    )
    return notice


def _query(**kwargs):
    from tools.json_query_tool import json_query

    return json.loads(json_query(**kwargs))


def test_json_spill_is_pretty_printed_with_a_shape(spill):
    assert spill["format"] == "json"
    assert spill["artifactRef"].endswith(".json")
    stored = open(spill["artifactRef"], encoding="utf-8").read()
    assert stored.count("\n") > 10
    # The string-encoded MCP body is decoded, so the file is one JSON document.
    assert json.loads(stored)["result"]["total"] == 5
    items = spill["shape"]["result"]["items"]
    assert items["type"] == "list" and items["length"] == 5
    assert "outcome" in items["itemKeys"]
    assert "json_query" in spill["nextAction"]


def test_group_by_counts_each_value(spill):
    answer = _query(path=spill["artifactRef"], select="result.items", group_by=["outcome"])

    assert answer["matched"] == 5
    assert answer["groups"][0] == {"outcome": "lost", "count": 3}
    assert {"outcome": "won", "count": 1} in answer["groups"]
    assert "items" not in answer


def test_where_and_fields(spill):
    answer = _query(
        path=spill["artifactRef"],
        select="result.items",
        where=[{"field": "outcome", "op": "eq", "value": "lost"}, {"field": "lost_reason", "op": "contains", "value": "reply"}],
        fields=["deal_id", "to_stage.name"],
    )

    assert answer["matched"] == 2
    assert answer["items"] == [
        {"deal_id": "d1", "to_stage.name": "LOST"},
        {"deal_id": "d5", "to_stage.name": "LOST"},
    ]


def test_count_only_and_paging(spill):
    counted = _query(path=spill["artifactRef"], select="result.items", where=[{"field": "lost_reason", "op": "missing"}], count_only=True)
    assert counted["matched"] == 2 and "items" not in counted

    page = _query(path=spill["artifactRef"], select="result.items", fields=["deal_id"], limit=2, offset=2)
    assert [item["deal_id"] for item in page["items"]] == ["d3", "d4"]
    assert page["next_offset"] == 4


def test_refuses_paths_outside_the_artifacts_folder(spill, tmp_path_factory):
    outside = tmp_path_factory.mktemp("elsewhere") / "secret.json"
    outside.write_text("{}", encoding="utf-8")

    answer = _query(path=str(outside))

    assert "error" in answer


def test_unknown_select_is_an_error(spill):
    assert "error" in _query(path=spill["artifactRef"], select="result.nope")


def test_reads_an_old_single_line_spill(monkeypatch, tmp_path):
    """Results stored before this change are raw one-line MCP payloads."""
    from tools import tool_result_artifacts as artifacts

    monkeypatch.setattr(artifacts, "_artifact_root", lambda: tmp_path)
    old = tmp_path / "session" / "call-old.txt"
    old.parent.mkdir()
    old.write_text(json.dumps({"result": json.dumps({"items": [{"a": 1}, {"a": 2}, {"a": 1}]})}), encoding="utf-8")

    answer = _query(path=str(old), select="result.items", group_by=["a"])

    assert answer["groups"][0] == {"a": "1", "count": 2}


def test_json_query_is_a_reference_tool():
    from toolsets import resolve_toolset

    assert "json_query" in resolve_toolset("reference")
