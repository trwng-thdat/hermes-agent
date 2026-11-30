from __future__ import annotations

import json


def test_small_result_stays_inline(monkeypatch, tmp_path):
    from tools import tool_result_artifacts as artifacts

    monkeypatch.setattr(artifacts, "_artifact_root", lambda: tmp_path)
    monkeypatch.setattr(artifacts, "_load_limits", lambda: (True, 100, 30))
    assert artifacts.externalize_large_tool_result(
        tool_name="small", result="ok"
    ) == "ok"


def test_large_result_becomes_preview_and_reference(monkeypatch, tmp_path):
    from tools import tool_result_artifacts as artifacts

    monkeypatch.setattr(artifacts, "_artifact_root", lambda: tmp_path)
    monkeypatch.setattr(artifacts, "_load_limits", lambda: (True, 100, 30))
    original = "abcdefghij" * 30

    compact = artifacts.externalize_large_tool_result(
        tool_name="mcp_list_customers",
        result=original,
        session_id="session/unsafe",
        tool_call_id="call:1",
    )
    payload = json.loads(compact)

    assert payload["externalized"] is True
    assert payload["originalChars"] == len(original)
    assert len(payload["preview"]) < len(original)
    assert open(payload["artifactRef"], encoding="utf-8").read() == original
    assert str(tmp_path) in payload["artifactRef"]


def test_error_result_is_never_externalized(monkeypatch, tmp_path):
    from tools import tool_result_artifacts as artifacts

    monkeypatch.setattr(artifacts, "_artifact_root", lambda: tmp_path)
    monkeypatch.setattr(artifacts, "_load_limits", lambda: (True, 20, 10))
    error = json.dumps({"success": False, "error": "x" * 100})

    assert artifacts.externalize_large_tool_result(
        tool_name="failing_tool", result=error
    ) == error
    assert list(tmp_path.rglob("*.txt")) == []


def _age(path, seconds_ago, now):
    import os

    os.utime(path, (now - seconds_ago, now - seconds_ago))


def test_prune_removes_sessions_older_than_retention(tmp_path):
    import time

    from tools import tool_result_artifacts as artifacts

    now = time.time()
    old = tmp_path / "cron_old"
    old.mkdir()
    (old / "call-1.json").write_text("{}", encoding="utf-8")
    fresh = tmp_path / "cron_fresh"
    fresh.mkdir()
    (fresh / "call-2.json").write_text("{}", encoding="utf-8")
    _age(old, 4 * 86_400, now)
    _age(fresh, 2 * 86_400, now)

    removed = artifacts.prune_old_artifacts(tmp_path, 3, now=now)

    assert removed == 1
    assert not old.exists()
    assert (fresh / "call-2.json").exists()


def test_prune_runs_at_most_once_an_hour(tmp_path):
    import time

    from tools import tool_result_artifacts as artifacts

    now = time.time()
    artifacts.prune_old_artifacts(tmp_path, 3, now=now)
    stale = tmp_path / "cron_stale"
    stale.mkdir()
    _age(stale, 10 * 86_400, now)

    assert artifacts.prune_old_artifacts(tmp_path, 3, now=now + 60) == 0
    assert stale.exists()
    assert artifacts.prune_old_artifacts(tmp_path, 3, now=now + 3_601) == 1


def test_zero_retention_keeps_everything(tmp_path):
    import time

    from tools import tool_result_artifacts as artifacts

    now = time.time()
    stale = tmp_path / "cron_stale"
    stale.mkdir()
    _age(stale, 30 * 86_400, now)

    assert artifacts.prune_old_artifacts(tmp_path, 0, now=now) == 0
    assert stale.exists()


def test_storing_a_result_sweeps_old_sessions(monkeypatch, tmp_path):
    import time

    from tools import tool_result_artifacts as artifacts

    monkeypatch.setattr(artifacts, "_artifact_root", lambda: tmp_path)
    monkeypatch.setattr(artifacts, "_load_limits", lambda: (True, 100, 30))
    monkeypatch.setattr(artifacts, "_load_retention_days", lambda: 3)
    stale = tmp_path / "cron_stale"
    stale.mkdir()
    _age(stale, 5 * 86_400, time.time())

    artifacts.externalize_large_tool_result(tool_name="big", result="x" * 500, session_id="cron_new")

    assert not stale.exists()
    assert (tmp_path / "cron_new").is_dir()
