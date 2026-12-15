"""``POST /api/gateway/restart`` from a dashboard that runs in its own container.

A ``docker compose`` deploy runs the gateway and the dashboard as two containers on one
``HERMES_HOME`` volume. The dashboard container never registers gateway s6 slots, so the spawned
``hermes gateway restart`` failed with "no such gateway 'default'" while the route answered
``ok: true`` — MCP tool changes never reached cron jobs. The route now asks the gateway to restart
over its control socket on the shared volume, and says so when nothing answers.
"""
from types import SimpleNamespace

import pytest


@pytest.fixture
def client(monkeypatch, _isolate_hermes_home):
    try:
        from starlette.testclient import TestClient
    except ImportError:
        pytest.skip("fastapi/starlette not installed")
    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app

    test_client = TestClient(app)
    test_client.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    return test_client


@pytest.fixture
def spawned(monkeypatch):
    calls = []

    def _spawn(profile=None):
        calls.append(profile)
        return SimpleNamespace(pid=4242), False

    monkeypatch.setattr("hermes_cli.web_server._spawn_gateway_restart", _spawn)
    return calls


def _dashboard_container(monkeypatch, value: bool):
    monkeypatch.setattr("hermes_cli.container_boot._read_container_argv", lambda: ("dashboard",))
    monkeypatch.setattr("hermes_cli.container_boot._is_dashboard_container", lambda argv: value)


def test_dashboard_container_restarts_the_gateway_over_the_control_socket(client, spawned, monkeypatch):
    _dashboard_container(monkeypatch, True)
    asked = []

    def _pause(home, **kwargs):
        asked.append(home)
        return {"pausing": True, "already_stopping": False, "pid": 335, "drain_timeout": 30.0}

    monkeypatch.setattr("gateway.control_socket.pause_gateway_for_update", _pause)

    resp = client.post("/api/gateway/restart")

    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is True
    assert body["via"] == "control-socket"
    assert body["pid"] == 335
    assert len(asked) == 1
    assert spawned == []


def test_dashboard_container_reports_a_gateway_that_does_not_answer(client, spawned, monkeypatch):
    _dashboard_container(monkeypatch, True)
    monkeypatch.setattr("gateway.control_socket.pause_gateway_for_update", lambda home, **kwargs: None)

    resp = client.post("/api/gateway/restart?profile=coder")

    assert resp.status_code == 503
    assert spawned == []


def test_a_restart_already_in_progress_is_still_ok(client, spawned, monkeypatch):
    _dashboard_container(monkeypatch, True)
    monkeypatch.setattr(
        "gateway.control_socket.pause_gateway_for_update",
        lambda home, **kwargs: {"pausing": False, "already_stopping": True, "pid": 335},
    )

    resp = client.post("/api/gateway/restart")

    assert resp.status_code == 200
    assert resp.json()["already_stopping"] is True


def test_other_installs_keep_spawning_the_cli_restart(client, spawned, monkeypatch):
    _dashboard_container(monkeypatch, False)

    resp = client.post("/api/gateway/restart?profile=coder")

    assert resp.status_code == 200
    assert resp.json() == {"ok": True, "pid": 4242, "name": "gateway-restart"}
    assert spawned == ["coder"]
