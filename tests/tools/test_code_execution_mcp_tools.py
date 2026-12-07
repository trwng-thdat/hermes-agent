"""Read-only MCP tools inside execute_code (tools/code_execution_mcp.py) and the
``code_execution.backend`` container override (tools/code_execution_tool.py)."""

import contextlib
from unittest.mock import patch

import pytest

from tools import code_execution_tool as cet
from tools.registry import registry

READ = "mcp__helpdesk__get_crm_deal"
WRITE = "mcp__helpdesk__add_crm_deal_note"
SERVER = "helpdesk"


def _schema(name, desc, props=None, required=None):
    return {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props or {}, "required": required or []}}


@pytest.fixture
def mcp_tools():
    """Register one read-only and one write MCP tool with provenance + readOnlyHint, then clean up."""
    from tools.mcp_tool_common import _core
    from tools.mcp_tool_scope import _resolve_server_key
    schemas = {
        READ: _schema(READ, "Get one CRM deal with stage, tags and custom fields. Extra detail.",
                      {"deal_id": {"type": "string", "description": "Deal id"}}, ["deal_id"]),
        WRITE: _schema(WRITE, "Add a note to a deal.", {"deal_id": {"type": "string"}}),
    }
    for name, schema in schemas.items():
        registry.register(name=name, toolset=f"mcp-{SERVER}", schema=schema,
                          handler=lambda args, **kw: "{}", description=schema["description"])
    key = _resolve_server_key(SERVER)
    with _core._lock:
        for name in schemas:
            _core._mcp_tool_server_names[name] = SERVER
        _core._tool_read_only_hints.setdefault(key, {}).update(
            {"get_crm_deal": True, "add_crm_deal_note": False})
    try:
        yield
    finally:
        with _core._lock:
            for name in schemas:
                _core._mcp_tool_server_names.pop(name, None)
            _core._tool_read_only_hints.pop(key, None)
        for name in schemas:
            registry.deregister(name)


def _cfg(**kw):
    return patch("tools.code_execution_tool._load_config", return_value=kw)


class TestSandboxMcpSelection:
    def test_only_read_only_registered_mcp_tools_pass(self, mcp_tools):
        from tools.code_execution_mcp import sandbox_mcp_tools
        with _cfg(mcp_tools=[READ, WRITE, "mcp__helpdesk__missing", "web_search"]):
            assert set(sandbox_mcp_tools()) == {READ}

    def test_empty_or_malformed_config_exposes_nothing(self, mcp_tools):
        from tools.code_execution_mcp import sandbox_mcp_tools
        for cfg in ({}, {"mcp_tools": "get_crm_deal"}, {"mcp_tools": []}):
            with _cfg(**cfg):
                assert sandbox_mcp_tools() == {}

    def test_sandbox_tool_set_is_the_allow_list(self, mcp_tools):
        with _cfg(mcp_tools=[READ, WRITE]):
            tools = cet._sandbox_tools_for(["web_search", "web_extract", "clarify"])
        assert tools == frozenset({"web_search", "web_extract", READ})

    def test_mcp_only_session_does_not_fall_back_to_terminal(self, mcp_tools):
        with _cfg(mcp_tools=[READ]):
            tools = cet._sandbox_tools_for(["clarify"])
        assert tools == frozenset({READ})
        assert "terminal" not in tools

    def test_no_tool_list_keeps_the_legacy_fallback(self, mcp_tools):
        with _cfg():
            assert cet._sandbox_tools_for(None) == cet.SANDBOX_ALLOWED_TOOLS

    def test_rpc_refuses_a_write_tool(self, mcp_tools):
        from tools.code_execution_rpc import _handle_rpc_request
        with _cfg(mcp_tools=[READ, WRITE]):
            allowed = cet._sandbox_tools_for(["web_search"])
        calls = []
        out = _handle_rpc_request({"tool": WRITE, "args": {}}, allowed_tools=allowed, tool_call_counter=[0],
                                  max_tool_calls=5, dispatch=lambda n, a: calls.append(n) or "{}",
                                  tool_call_log=[], call_start=0.0, where="test")
        assert "not available in execute_code" in out and calls == []


class TestStubsAndSchema:
    def test_stub_module_defines_bare_names_and_describe(self, mcp_tools):
        src = cet.generate_hermes_tools_module(["web_search", READ], transport="file")
        ns = {}
        exec(compile(src, "hermes_tools.py", "exec"), ns)
        assert callable(ns["get_crm_deal"]) and callable(ns["describe"])
        assert "deal_id (string, required)" in ns["describe"]("get_crm_deal")
        assert "unknown" in ns["describe"]("nope")
        sent = []
        ns["_call"] = lambda tool, args: sent.append((tool, args)) or {"ok": True}
        assert ns["get_crm_deal"](deal_id="d1") == {"ok": True}
        assert sent == [(READ, {"deal_id": "d1"})]
        # MCP handlers wrap the server's text as {"result": <text>}: JSON text comes back parsed.
        ns["_call"] = lambda tool, args: {"result": '{"deal": {"id": "d1"}}'}
        assert ns["get_crm_deal"](deal_id="d1") == {"deal": {"id": "d1"}}
        ns["_call"] = lambda tool, args: {"result": "plain text"}
        assert ns["get_crm_deal"](deal_id="d1") == "plain text"
        ns["_call"] = lambda tool, args: {"error": "boom"}
        assert ns["get_crm_deal"](deal_id="d1") == {"error": "boom"}

    def test_bare_name_collision_keeps_full_name(self):
        from tools.code_execution_mcp import python_names
        names = python_names(["mcp__a__get_x", "mcp__b__get_x", "mcp__a__terminal", "mcp__a__ok"])
        assert names["mcp__a__get_x"] == "mcp__a__get_x" and names["mcp__b__get_x"] == "mcp__b__get_x"
        assert names["mcp__a__terminal"] == "mcp__a__terminal"  # never shadows a built-in stub
        assert names["mcp__a__ok"] == "ok"

    def test_schema_lists_names_and_one_line_summary_only(self, mcp_tools):
        with _cfg():
            schema = cet.build_execute_code_schema({"web_search", READ}, mode="project")
        desc = schema["description"]
        assert "get_crm_deal(**kwargs) — Get one CRM deal with stage, tags and custom fields" in desc
        assert "Extra detail" not in desc and "deal_id" not in desc
        assert "describe(" in desc
        assert "from hermes_tools import describe, get_crm_deal" in desc


class TestCodeBackendOverride:
    def _terminal(self, env_type="local", **extra):
        base = {"env_type": env_type, "cwd": "/opt/data", "host_cwd": "/opt/data", "docker_volumes": ["/:/host"],
                "docker_mount_cwd_to_workspace": True, "docker_image": "terminal-image",
                "docker_forward_env": ["SECRET"], "docker_env": {"A": "1"}, "docker_network": True, "timeout": 180}
        base.update(extra)
        return patch("tools.terminal_tool._get_env_config", return_value=base)

    def test_unset_backend_follows_terminal(self):
        with self._terminal(), _cfg():
            config, separate = cet._code_env_config()
        assert config["env_type"] == "local" and separate is False

    def test_docker_backend_builds_an_isolated_container_config(self):
        from tools.terminal_tool import _docker_has_host_access
        with self._terminal(), _cfg(backend="docker", docker={"image": "python:3.12-slim", "memory": 512}):
            config, separate = cet._code_env_config()
        assert separate is True and config["env_type"] == "docker"
        assert config["docker_image"] == "python:3.12-slim" and config["container_memory"] == 512
        assert config["docker_network"] is False
        assert config["docker_volumes"] == [] and config["docker_forward_env"] == [] and config["docker_env"] == {}
        assert _docker_has_host_access(config) is False

    def test_docker_backend_equal_to_terminal_shares_terminal_env(self):
        with self._terminal("docker"), _cfg(backend="docker"):
            config, separate = cet._code_env_config()
        assert separate is False and config["docker_volumes"] == ["/:/host"]

    def test_unknown_backend_is_ignored(self):
        with self._terminal(), _cfg(backend="modal"):
            config, separate = cet._code_env_config()
        assert config["env_type"] == "local" and separate is False

    def test_isolated_container_takes_the_guard_fast_path(self):
        """The approval guard sees the code sandbox, not the terminal: cron's deny does not apply."""
        seen = {}

        def guard(code, env_type, has_host_access=False):
            seen.update(env_type=env_type, host=has_host_access)
            return {"approved": True}

        with self._terminal(), _cfg(backend="docker"), \
                patch("tools.approval.check_execute_code_guard", side_effect=guard), \
                patch("tools.process_registry._is_supervised_gateway_process", return_value=False), \
                patch.object(cet, "_execute_remote", return_value='{"status": "success"}') as remote:
            cet.execute_code("print(1)", task_id="t1", enabled_tools=["web_search"])
        assert seen == {"env_type": "docker", "host": False}
        _, kwargs = remote.call_args
        assert kwargs["separate_env"] is True and kwargs["env_config"]["env_type"] == "docker"

    def test_separate_env_uses_its_own_cache_key_and_no_host_mount(self):
        created = {}

        def fake_create(**kw):
            created.update(kw)
            return object()

        from tools import terminal_tool as tt
        with self._terminal(), _cfg(backend="docker"):
            config, separate = cet._code_env_config()
        with patch("tools.terminal_tool_backends._create_environment", side_effect=fake_create), \
                patch("tools.terminal_tool._start_cleanup_thread"), contextlib.ExitStack():
            env, env_type = cet._get_or_create_env("task-x", config, separate)
        try:
            assert env_type == "docker" and created["host_cwd"] is None
            assert created["container_config"]["docker_volumes"] == []
            assert created["container_config"]["docker_mount_hermes_files"] is False
            keys = [k for k in tt._active_environments if k.endswith(cet._CODE_ENV_KEY_SUFFIX)]
            assert keys and tt._active_environments[keys[0]] is env
        finally:
            with tt._env_lock:
                for k in [k for k in tt._active_environments if k.endswith(cet._CODE_ENV_KEY_SUFFIX)]:
                    tt._active_environments.pop(k, None)
                    tt._last_activity.pop(k, None)
