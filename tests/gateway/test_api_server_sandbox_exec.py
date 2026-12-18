"""``POST /v1/sandbox/exec`` runs a stored script in a profile's sandbox with no agent turn."""

import asyncio
import json
import threading
import time
from contextlib import contextmanager

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.platforms import api_server_sandbox_exec as sandbox_exec
from gateway.platforms.api_server import APIServerAdapter

KEY = "k" * 32


def _app(adapter: APIServerAdapter) -> web.Application:
    app = web.Application()
    for method, path, handler in sandbox_exec._http_routes(adapter):
        app.router.add_route(method, path, handler)
    return app


@pytest.fixture
def calls(monkeypatch):
    seen = {"exec": [], "scopes": [], "session": [], "order": [], "missing": [], "discovered": []}

    def fake_execute_code(code, task_id=None, enabled_tools=None, reset=False):
        seen["order"].append("exec")
        seen["exec"].append({"code": code, "task_id": task_id, "enabled_tools": enabled_tools, "reset": reset})
        return json.dumps({"status": "success", "output": "Hoàn thành\n", "tool_calls_made": 2})

    def fake_discover_mcp_tools(allowed_mcp_names=None):
        seen["order"].append("discover")
        seen["discovered"].append(allowed_mcp_names)
        if seen["missing"]:
            seen["missing"].pop(0)
        return []

    # Each listing returns the head of "missing" (a list per call), so a test can say what
    # discovery fixed: [[before], [after]].
    monkeypatch.setattr("tools.mcp_tool_discovery.discover_mcp_tools", fake_discover_mcp_tools)
    monkeypatch.setattr(sandbox_exec, "_missing_mcp_tools", lambda: list(seen["missing"][0]) if seen["missing"] else [])

    def fake_set_session_vars(**kwargs):
        seen["session"].append(kwargs)
        return []

    monkeypatch.setattr("tools.code_execution_tool.execute_code", fake_execute_code)
    monkeypatch.setattr("gateway.session_context.set_session_vars", fake_set_session_vars)
    monkeypatch.setattr("gateway.session_context.clear_session_vars", lambda tokens: None)
    monkeypatch.setattr(sandbox_exec, "_served_profiles", lambda: {"sales"})
    return seen


@pytest.fixture
def adapter(monkeypatch, calls):
    adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={"key": KEY}))
    monkeypatch.setattr(adapter, "_expected_api_key", lambda: KEY)

    @contextmanager
    def scope(profile):
        calls["scopes"].append(profile)
        calls["order"].append("scope")
        yield

    monkeypatch.setattr(adapter, "_profile_scope", scope)
    return adapter


async def _post(adapter, body, key=KEY):
    async with TestClient(TestServer(_app(adapter))) as client:
        response = await client.post(
            "/v1/sandbox/exec", json=body, headers={"Authorization": f"Bearer {key}"})
        return response.status, await response.json()


def _call(*args, **kwargs):
    return asyncio.run(_post(*args, **kwargs))


def test_runs_the_code_in_the_named_profile_with_mcp_tools_only(adapter, calls):
    status, body = _call(adapter, {"code": "print(1)", "profile": "sales", "user_id": "u1"})

    assert status == 200
    assert body["status"] == "success"
    assert calls["scopes"] == ["sales"]
    assert calls["exec"] == [{
        "code": "print(1)", "task_id": "sandbox-exec:sales", "enabled_tools": ["execute_code"], "reset": True}]
    assert calls["session"][0]["user_id"] == "u1"
    assert calls["session"][0]["profile"] == "sales"


def test_refuses_a_wrong_key(adapter, calls):
    status, _ = _call(adapter, {"code": "print(1)", "profile": "sales"}, key="x" * 32)

    assert status == 401
    assert calls["exec"] == []


def test_refuses_a_profile_this_gateway_does_not_serve(adapter, calls):
    status, body = _call(adapter, {"code": "print(1)", "profile": "other"})

    assert status == 404
    assert body["error"]["code"] == "unknown_profile"
    assert calls["exec"] == []


@pytest.mark.parametrize("payload, code", [
    ({"profile": "sales"}, "missing_code"),
    ({"code": "   ", "profile": "sales"}, "missing_code"),
    ({"code": "x" * (sandbox_exec.MAX_CODE_BYTES + 1), "profile": "sales"}, "code_too_large"),
])
def test_refuses_bad_code(adapter, calls, payload, code):
    status, body = _call(adapter, payload)

    assert status in (400, 413)
    assert body["error"]["code"] == code
    assert calls["exec"] == []


def test_no_profile_runs_in_the_default_scope(adapter, calls):
    status, _ = _call(adapter, {"code": "print(1)"})

    assert status == 200
    assert calls["scopes"] == [None]
    assert calls["exec"][0]["task_id"] == "sandbox-exec:default"


def test_skips_discovery_when_every_sandbox_tool_is_there(adapter, calls):
    status, body = _call(adapter, {"code": "print(1)", "profile": "sales"})

    assert status == 200
    assert calls["order"] == ["scope", "exec"]
    assert "mcp_missing" not in body


def test_connects_only_the_servers_of_missing_tools_before_running(adapter, calls):
    calls["missing"].extend([["mcp__helpdesk__get_crm_deal", "mcp__helpdesk__create_crm_deal"], []])

    status, body = _call(adapter, {"code": "print(1)", "profile": "sales"})

    assert status == 200
    assert calls["order"] == ["scope", "discover", "exec"]
    assert calls["discovered"] == [["helpdesk"]]
    assert "mcp_missing" not in body


def test_reports_configured_tools_still_missing_after_discovery(adapter, calls):
    still = ["mcp__helpdesk__get_crm_deal", "mcp__helpdesk__search_customers"]
    calls["missing"].extend([still, still])

    status, body = _call(adapter, {"code": "print(1)", "profile": "sales"})

    assert status == 200
    assert body["status"] == "success"
    assert body["mcp_missing"] == still


def test_a_failed_discovery_still_runs_the_script(adapter, calls, monkeypatch):
    calls["missing"].append(["mcp__helpdesk__get_crm_deal"])

    def broken(allowed_mcp_names=None):
        raise RuntimeError("helpdesk unreachable")

    monkeypatch.setattr("tools.mcp_tool_discovery.discover_mcp_tools", broken)

    status, body = _call(adapter, {"code": "print(1)", "profile": "sales"})

    assert status == 200
    assert body["status"] == "success"
    assert body["mcp_missing"] == ["mcp__helpdesk__get_crm_deal"]
    assert len(calls["exec"]) == 1


def test_a_hung_discovery_does_not_hold_the_script(adapter, calls, monkeypatch):
    calls["missing"].append(["mcp__helpdesk__get_crm_deal"])
    release = threading.Event()
    monkeypatch.setattr(sandbox_exec, "_DISCOVERY_WAIT_S", 0.2)
    monkeypatch.setattr("tools.mcp_tool_discovery.discover_mcp_tools", lambda allowed_mcp_names=None: release.wait(5))

    started = time.monotonic()
    status, body = _call(adapter, {"code": "print(1)", "profile": "sales"})
    release.set()

    assert status == 200
    assert time.monotonic() - started < 3
    assert len(calls["exec"]) == 1


def test_server_of_reads_the_mcp_prefix():
    assert sandbox_exec._server_of("mcp__helpdesk__get_crm_deal") == "helpdesk"
    assert sandbox_exec._server_of("execute_code") is None


def test_missing_tools_compares_config_with_what_the_sandbox_exposes(monkeypatch):
    lists = {"mcp_tools": ["mcp__helpdesk__get_crm_deal"], "mcp_write_tools": ["mcp__helpdesk__create_crm_deal", "mcp__jarvisclaw__slack_send_message"]}
    monkeypatch.setattr("tools.code_execution_mcp._configured_names", lambda key="mcp_tools": lists[key])
    monkeypatch.setattr("tools.code_execution_mcp.sandbox_mcp_tools", lambda: {"mcp__jarvisclaw__slack_send_message": {}})

    assert sandbox_exec._missing_mcp_tools() == ["mcp__helpdesk__create_crm_deal", "mcp__helpdesk__get_crm_deal"]
