"""A ``"bare": true`` run is one plain model call: no tools, no skills index, no memory.

The calling backend (wiki ingest) sends the whole task in ``instructions`` + ``input`` and
forbids tools, so the agent scaffold would only be paid for on every call.
"""

import asyncio
from unittest.mock import MagicMock, patch

import pytest
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.platforms.api_server import APIServerAdapter
from tests.gateway.test_api_server_runs import _create_runs_app


def _stub_runtime(monkeypatch, captured):
    class FakeAgent:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr("run_agent.AIAgent", FakeAgent)
    monkeypatch.setattr(
        "gateway.run._resolve_runtime_agent_kwargs",
        lambda: {"provider": "anthropic", "base_url": "https://example.test/v1"},
    )
    monkeypatch.setattr("gateway.run._resolve_gateway_model", lambda: "model-test")
    monkeypatch.setattr("gateway.run._load_gateway_config", lambda: {})
    monkeypatch.setattr(
        "gateway.run.GatewayRunner._load_reasoning_config", staticmethod(lambda model="": None)
    )
    monkeypatch.setattr("gateway.run.GatewayRunner._load_fallback_model", staticmethod(lambda: None))
    monkeypatch.setattr("gateway.run._current_max_iterations", lambda: 90)
    monkeypatch.setattr("hermes_cli.tools_config._get_platform_tools", lambda *_: {"file", "skills"})
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    monkeypatch.setattr(adapter, "_ensure_session_db", lambda: None)
    return adapter


def test_bare_agent_gets_no_toolsets_context_files_or_memory(monkeypatch):
    monkeypatch.delenv("HERMES_IGNORE_RULES", raising=False)
    captured = {}
    adapter = _stub_runtime(monkeypatch, captured)

    agent = adapter._create_agent(ephemeral_system_prompt="Answer with JSON.", session_id="s1", bare=True)

    assert agent._bare_run is True
    assert captured["enabled_toolsets"] == []
    assert captured["skip_context_files"] is True
    assert captured["skip_memory"] is True
    assert captured["skip_background_review"] is True
    # The task itself still reaches the model.
    assert captured["ephemeral_system_prompt"] == "Answer with JSON."


def test_other_runs_keep_the_platform_toolsets(monkeypatch):
    monkeypatch.delenv("HERMES_IGNORE_RULES", raising=False)
    captured = {}
    adapter = _stub_runtime(monkeypatch, captured)

    agent = adapter._create_agent(ephemeral_system_prompt="x", session_id="s1")

    assert not hasattr(agent, "_bare_run")
    assert captured["enabled_toolsets"] == ["file", "skills"]
    assert captured["skip_context_files"] is False
    assert captured["skip_memory"] is False
    assert "skip_background_review" not in captured


async def _create_kwargs_for(body):
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    app = _create_runs_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        with patch.object(adapter, "_create_agent") as mock_create:
            mock_agent = MagicMock()
            mock_agent.run_conversation.return_value = {"final_response": "{}"}
            mock_agent.session_prompt_tokens = 0
            mock_agent.session_completion_tokens = 0
            mock_agent.session_total_tokens = 0
            mock_create.return_value = mock_agent
            resp = await cli.post("/v1/runs", json=body)
            assert resp.status == 202
            for _ in range(40):
                if mock_create.call_args is not None:
                    break
                await asyncio.sleep(0.05)
    return mock_create.call_args.kwargs


@pytest.mark.parametrize("value", [True, "true"])
@pytest.mark.asyncio
async def test_run_request_asks_for_a_bare_agent(value):
    kwargs = await _create_kwargs_for({"input": "doc", "instructions": "Answer with JSON.", "bare": value})
    assert kwargs["bare"] is True
    assert kwargs["ephemeral_system_prompt"] == "Answer with JSON."


@pytest.mark.parametrize("body", [{"input": "doc"}, {"input": "doc", "bare": False}, {"input": "doc", "bare": "no"}])
@pytest.mark.asyncio
async def test_a_run_that_does_not_ask_is_created_as_before(body):
    kwargs = await _create_kwargs_for(body)
    assert "bare" not in kwargs


def _real_agent(**overrides):
    from run_agent import AIAgent

    return AIAgent(
        model="anthropic/claude-sonnet-4", api_key="test", base_url="https://openrouter.ai/api/v1",
        provider="openrouter", max_iterations=5, quiet_mode=True, platform="api_server", **overrides)


def test_a_real_bare_agent_sends_no_tools_and_no_tool_scaffold():
    from agent.system_prompt import build_system_prompt

    bare = _real_agent(enabled_toolsets=[], skip_context_files=True, skip_memory=True)
    bare._bare_run = True
    full = _real_agent(enabled_toolsets=["file", "skills"], skip_context_files=True, skip_memory=True)

    assert not bare.tools
    assert not bare.valid_tool_names
    assert full.tools

    bare_prompt = build_system_prompt(bare)
    full_prompt = build_system_prompt(full)
    # None of the blocks that only exist for tool use, and no skills index.
    for marker in ("skill_view", "skills_list", "<available_skills>"):
        assert marker not in bare_prompt
    # Nor the chat-surface and profile notes: the caller's instructions own the output format.
    assert "responding through an API server" in full_prompt
    assert "responding through an API server" not in bare_prompt
    assert "Active Hermes profile" not in bare_prompt
    assert len(bare_prompt) < len(full_prompt)
