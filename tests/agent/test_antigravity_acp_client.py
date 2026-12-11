"""Antigravity ACP provider: agy's own agent stays passive, Hermes tools go through the bridge."""

from __future__ import annotations

import io
import os
import shutil
import json
import unittest
from unittest.mock import patch

from providers import get_provider_profile


class _FakeProcess:
    def __init__(self) -> None:
        self.stdin = io.StringIO()


def _client(**kwargs):
    return get_provider_profile("antigravity-acp").create_client(acp_cwd="/tmp", **kwargs)


class AntigravityACPProfileTests(unittest.TestCase):
    def test_profile_is_an_external_process_acp_provider(self) -> None:
        profile = get_provider_profile("antigravity-acp")
        self.assertEqual(profile.auth_type, "external_process")
        self.assertEqual(profile.base_url, "acp://antigravity")
        self.assertEqual(profile.process_command, "agy")
        self.assertEqual(profile.process_args[0], "acp")
        self.assertNotIn("--dangerously-skip-permissions", profile.process_args)
        self.assertEqual(profile.fallback_models, ("gemini-4-hydrogen",))

    def test_does_not_claim_the_community_plugin_aliases(self) -> None:
        aliases = get_provider_profile("antigravity-acp").aliases
        self.assertNotIn("antigravity", aliases)
        self.assertNotIn("agy", aliases)

    def test_command_and_args_can_be_overridden(self) -> None:
        env = {"HERMES_ANTIGRAVITY_ACP_COMMAND": "/opt/agy", "HERMES_ANTIGRAVITY_ACP_ARGS": "acp --stdio"}
        with patch.dict("os.environ", env):
            client = get_provider_profile("antigravity-acp").create_client(acp_cwd="/tmp")
        self.assertEqual(client._acp_command, "/opt/agy")
        self.assertEqual(client._acp_args, ["acp", "--stdio"])

    def test_child_keeps_the_real_home_where_agy_signs_in(self) -> None:
        client = get_provider_profile("antigravity-acp").create_client(acp_cwd="/tmp")
        with patch("tools.environments.local.hermes_subprocess_env", return_value={"HOME": "/data/home"}), \
                patch("hermes_constants.apply_subprocess_home_env",
                      side_effect=lambda env: env.update(HERMES_REAL_HOME="/data")):
            self.assertEqual(client._subprocess_env()["HOME"], "/data")
            with patch.dict("os.environ", {"HERMES_ANTIGRAVITY_ACP_HOME": "/srv/agy"}):
                self.assertEqual(client._subprocess_env()["HOME"], "/srv/agy")

    def test_child_env_carries_no_provider_keys(self) -> None:
        keys = {"OPENAI_API_KEY": "sk-1", "ANTHROPIC_API_KEY": "sk-2", "OPENROUTER_API_KEY": "sk-3",
                "GEMINI_API_KEY": "g-1"}
        client = get_provider_profile("antigravity-acp").create_client(acp_cwd="/tmp")
        with patch.dict("os.environ", keys):
            env = client._subprocess_env()
        self.assertFalse(set(keys) & set(env), sorted(set(keys) & set(env)))
        self.assertIn("PATH", env)

    def test_close_removes_only_its_own_scratch_workspace(self) -> None:
        import os

        client = get_provider_profile("antigravity-acp").create_client()
        workspace = client._acp_cwd
        self.assertTrue(os.path.isdir(workspace))
        client.close()
        self.assertFalse(os.path.exists(workspace))
        given = get_provider_profile("antigravity-acp").create_client(acp_cwd="/tmp")
        given.close()
        self.assertTrue(os.path.isdir("/tmp"))

    def test_defaults_to_an_empty_scratch_workspace(self) -> None:
        client = get_provider_profile("antigravity-acp").create_client()
        self.assertIn("hermes-antigravity-acp-", client._acp_cwd)


_SESSION = {
    "sessionId": "s1",
    "models": {"currentModelId": "gemini-4-hydrogen-high", "availableModels": [
        {"modelId": "gemini-4-hydrogen-high", "name": "Gemini 4 Hydrogen (High)"},
        {"modelId": "gemini-4-hydrogen-xhigh", "name": "Gemini 4 Hydrogen (XHigh)"},
        {"modelId": "gemini-4-hydrogen-medium", "name": "Gemini 4 Hydrogen (Medium)"},
        {"modelId": "gemini-4-hydrogen-low", "name": "Gemini 4 Hydrogen (Low)"},
    ]},
    "configOptions": [
        {"id": "model", "category": "model", "currentValue": "gemini-4-hydrogen",
         "options": [{"value": "gemini-4-hydrogen", "name": "Gemini 4 Hydrogen"}]},
        {"id": "thought_level", "category": "thought_level", "currentValue": "high",
         "options": [{"value": v} for v in ("low", "medium", "high", "xhigh")]},
    ],
}


class _FakeSession:
    def __init__(self, session: dict) -> None:
        self.session, self.calls = session, []

    def __call__(self, timeout_seconds, *, allow_file_requests=True):
        import contextlib

        @contextlib.contextmanager
        def ctx():
            def request(method, params, *, text_parts=None, reasoning_parts=None):
                self.calls.append((method, params))
                if text_parts is not None:
                    text_parts.append("OK")
                return {}
            yield self.session, request
        return ctx()


class AntigravityACPModelTests(unittest.TestCase):
    def _client_with(self, session: dict):
        client, fake = _client(), _FakeSession(session)
        client._session = fake
        return client, fake

    def _sets(self, fake) -> list[tuple[str, str]]:
        return [(p["configId"], p["value"]) for m, p in fake.calls if m == "session/set_config_option"]

    def test_lists_one_model_not_the_effort_variants(self) -> None:
        client, _ = self._client_with(_SESSION)
        self.assertEqual(client.list_models(), ["gemini-4-hydrogen"])

    def test_maps_each_effort_to_a_thought_level(self) -> None:
        for effort, level in (("low", "low"), ("medium", "medium"), ("xhigh", "xhigh"),
                              ("max", "xhigh"), ("ultra", "xhigh"), ("minimal", "low")):
            client, fake = self._client_with(_SESSION)
            client._run_prompt("hi", timeout_seconds=5, model="gemini-4-hydrogen", effort=effort)
            self.assertEqual(self._sets(fake), [("thought_level", level)], effort)
            self.assertEqual(fake.calls[-1][0], "session/prompt")

    def test_leaves_agy_default_without_effort_or_when_already_current(self) -> None:
        for effort in (None, "", "none", "high"):
            client, fake = self._client_with(_SESSION)
            client._run_prompt("hi", timeout_seconds=5, model="gemini-4-hydrogen", effort=effort)
            self.assertEqual([c[0] for c in fake.calls], ["session/prompt"], effort)

    def test_legacy_variant_id_maps_to_model_and_thought_level(self) -> None:
        client, fake = self._client_with(_SESSION)
        client._run_prompt("hi", timeout_seconds=5, model="gemini-4-hydrogen-low")
        self.assertEqual(self._sets(fake), [("thought_level", "low")])

    def test_explicit_effort_wins_over_a_legacy_variant_suffix(self) -> None:
        client, fake = self._client_with(_SESSION)
        client._run_prompt("hi", timeout_seconds=5, model="gemini-4-hydrogen-low", effort="xhigh")
        self.assertEqual(self._sets(fake), [("thought_level", "xhigh")])

    def test_skips_an_unknown_model(self) -> None:
        client, fake = self._client_with(_SESSION)
        client._run_prompt("hi", timeout_seconds=5, model="gemini-9")
        self.assertEqual([c[0] for c in fake.calls], ["session/prompt"])

    def test_chat_completion_passes_reasoning_effort_through(self) -> None:
        client = _client()
        with patch.object(client, "_run_prompt", return_value=("hi", "")) as run:
            client._create_chat_completion(model="gemini-4-hydrogen", messages=[{"role": "user", "content": "x"}],
                                           reasoning_effort="low")
        self.assertEqual(run.call_args.kwargs["effort"], "low")

    def test_profile_hands_hermes_reasoning_config_to_the_client(self) -> None:
        profile = get_provider_profile("antigravity-acp")
        self.assertEqual(profile.build_api_kwargs_extras(reasoning_config={"enabled": True, "effort": "xhigh"}),
                         ({}, {"reasoning_effort": "xhigh"}))
        self.assertEqual(profile.build_api_kwargs_extras(reasoning_config={"enabled": False}), ({}, {}))
        self.assertEqual(profile.build_api_kwargs_extras(reasoning_config=None), ({}, {}))


class AntigravityACPEffortPickerTests(unittest.TestCase):
    def test_declares_agys_four_thinking_levels(self) -> None:
        profile = get_provider_profile("antigravity-acp")
        self.assertEqual(profile.supported_reasoning_efforts("gemini-4-hydrogen"), ("low", "medium", "high", "xhigh"))

    def test_declared_levels_follow_what_agy_advertised(self) -> None:
        from importlib import import_module

        options = import_module(type(get_provider_profile("antigravity-acp")).__module__ + ".session_options")
        client, fake = _client(), _FakeSession({**_SESSION, "configOptions": [
            {"id": "thought_level", "options": [{"value": "low"}, {"value": "high"}]}]})
        client._session = fake
        self.addCleanup(setattr, options, "_advertised_thought_levels", ())
        client.list_models()
        self.assertEqual(get_provider_profile("antigravity-acp").supported_reasoning_efforts(None), ("low", "high"))

    def test_options_capabilities_carry_the_declared_efforts(self) -> None:
        from hermes_cli.inventory import _apply_capabilities

        rows = [{"slug": "antigravity-acp", "models": ["gemini-4-hydrogen"]}, {"slug": "openai-api", "models": ["gpt-x"]}]
        _apply_capabilities(rows)
        self.assertEqual(rows[0]["capabilities"]["gemini-4-hydrogen"]["efforts"], ["low", "medium", "high", "xhigh"])
        self.assertNotIn("efforts", rows[1]["capabilities"]["gpt-x"])


class AntigravityACPClientTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = _client()

    def _dispatch(self, message: dict) -> dict:
        process = _FakeProcess()
        handled = self.client._handle_server_message(
            message, process=process, cwd="/tmp", text_parts=[], reasoning_parts=[])
        self.assertTrue(handled)
        return json.loads(process.stdin.getvalue().strip())

    def test_rejects_permission_requests_with_the_reject_option(self) -> None:
        response = self._dispatch({
            "jsonrpc": "2.0", "id": 7, "method": "session/request_permission",
            "params": {"options": [
                {"optionId": "allow", "kind": "allow_once"},
                {"optionId": "no", "kind": "reject_once"},
            ]},
        })
        self.assertEqual(response["result"], {"outcome": {"outcome": "selected", "optionId": "no"}})

    def test_cancels_permission_requests_without_a_reject_option(self) -> None:
        response = self._dispatch({
            "jsonrpc": "2.0", "id": 8, "method": "session/request_permission",
            "params": {"options": [{"optionId": "allow", "kind": "allow_once"}]},
        })
        self.assertEqual(response["result"], {"outcome": {"outcome": "cancelled"}})

    def test_refuses_file_and_terminal_requests(self) -> None:
        for method in ("fs/read_text_file", "fs/write_text_file", "terminal/create"):
            response = self._dispatch({"jsonrpc": "2.0", "id": 9, "method": method, "params": {"path": "/tmp/x"}})
            self.assertEqual(response["error"]["code"], -32601)

    def test_collects_message_chunks(self) -> None:
        text_parts: list[str] = []
        process = _FakeProcess()
        self.client._handle_server_message(
            {"jsonrpc": "2.0", "method": "session/update", "params": {"update": {
                "sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "PONG"}}}},
            process=process, cwd="/tmp", text_parts=text_parts, reasoning_parts=[])
        self.assertEqual(text_parts, ["PONG"])
        self.assertEqual(process.stdin.getvalue(), "")

    def test_prompt_forbids_native_tools_and_lists_hermes_tools(self) -> None:
        tools = [{"type": "function", "function": {"name": "web_search", "parameters": {"type": "object"}}}]
        with patch.object(self.client, "_run_prompt", return_value=("hi", "")) as run:
            self.client._create_chat_completion(
                model="antigravity-acp", messages=[{"role": "user", "content": "hello"}], tools=tools)
        prompt = run.call_args.args[0]
        self.assertIn("Never use your own built-in tools", prompt)
        self.assertIn("web_search", prompt)
        self.assertIn("User:\nhello", prompt)
        self.assertIsNone(run.call_args.kwargs["model"])

    def test_passes_a_real_model_through(self) -> None:
        with patch.object(self.client, "_run_prompt", return_value=("hi", "")) as run:
            self.client._create_chat_completion(model="gemini-4-hydrogen", messages=[{"role": "user", "content": "x"}])
        self.assertEqual(run.call_args.kwargs["model"], "gemini-4-hydrogen")

    def test_tool_call_blocks_become_tool_calls(self) -> None:
        reply = ('<tool_call>{"id":"c1","type":"function","function":{"name":"web_search",'
                 '"arguments":"{\\"q\\":\\"x\\"}"}}</tool_call>')
        with patch.object(self.client, "_run_prompt", return_value=(reply, "")):
            completion = self.client._create_chat_completion(model=None, messages=[{"role": "user", "content": "x"}])
        choice = completion.choices[0]
        self.assertEqual(choice.finish_reason, "tool_calls")
        self.assertEqual(choice.message.tool_calls[0].function.name, "web_search")

    def test_missing_cli_names_antigravity(self) -> None:
        client = _client(acp_command="/nonexistent/agy-missing")
        with self.assertRaises(RuntimeError) as ctx:
            client._spawn()
        self.assertIn("Antigravity", str(ctx.exception))

    def test_spawn_recreates_a_pruned_workspace(self) -> None:
        client = get_provider_profile("antigravity-acp").create_client(acp_command="/nonexistent/agy-missing")
        try:
            shutil.rmtree(client._acp_cwd)
            with self.assertRaises(RuntimeError):
                client._spawn()
            self.assertTrue(os.path.isdir(client._acp_cwd))
        finally:
            client.close()
            self.assertFalse(os.path.exists(client._acp_cwd))


if __name__ == "__main__":
    unittest.main()
