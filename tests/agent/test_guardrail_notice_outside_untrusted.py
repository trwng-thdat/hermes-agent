"""Hermes's own tool-loop guidance must reach the model OUTSIDE the untrusted-data wrapper.

`mcp_*`, `browser_*` and web results are wrapped in a block the model is told not to take
directives from. A loop warning appended inside that block reads as data, so a model looping on
an MCP tool was told to change course in the one place it is told to ignore.
"""
import json
from unittest.mock import patch

from agent.tool_dispatch_helpers import make_tool_result_message
from tests.agent.test_tool_call_guardrail_runtime import (
    _hard_stop_config,
    _make_agent,
    _mock_response,
    _mock_tool_call,
)

MCP_TOOL = "mcp_helpdesk_update_deal"
# Long enough to be wrapped (results under 32 chars are not).
LONG_ERROR = json.dumps({"error": "permission denied: this account may not update deal 123"})
CLOSE = "</untrusted_tool_result>"


def _run(agent, calls: int):
    args = json.dumps({"dealId": "123", "stage": "won"})
    responses = [
        _mock_response(content="", finish_reason="tool_calls",
                       tool_calls=[_mock_tool_call(MCP_TOOL, args, f"c{i}")])
        for i in range(1, calls + 1)
    ]
    responses.append(_mock_response(content="done", finish_reason="stop", tool_calls=None))
    agent.client.chat.completions.create.side_effect = responses
    with (
        patch("model_tools.handle_function_call", return_value=LONG_ERROR),
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
    ):
        result = agent.run_conversation("move the deal")
    return [m["content"] for m in result["messages"] if m.get("role") == "tool"], result


def test_loop_warning_on_mcp_tool_sits_after_the_wrapper():
    contents, _ = _run(_make_agent(MCP_TOOL), calls=3)
    warned = [c for c in contents if "repeated_exact_failure_warning" in c]
    assert warned, contents
    for c in warned:
        assert c.startswith("<untrusted_tool_result"), c      # the tool's output is still wrapped
        assert c.index(CLOSE) < c.index("[Tool loop warning"), c
        assert "permission denied" in c[: c.index(CLOSE)]       # ...and stays inside it


def test_guardrail_block_on_mcp_tool_is_not_wrapped():
    agent = _make_agent(MCP_TOOL, config=_hard_stop_config())
    contents, result = _run(agent, calls=3)
    blocked = contents[-1]
    assert "<untrusted_tool_result" not in blocked, blocked
    assert result.get("guardrail"), result


def test_session_end_hook_names_the_halted_tool():
    import agent.turn_finalizer as finalizer

    seen = []
    real = finalizer._invoke_hook_safely

    def spy(name, logger, **kwargs):
        if name == "on_session_end":
            seen.append(kwargs)
        return real(name, logger, **kwargs)

    agent = _make_agent(MCP_TOOL, config=_hard_stop_config())
    with patch.object(finalizer, "_invoke_hook_safely", spy):
        _run(agent, calls=3)
    end = seen[-1]
    assert end["turn_exit_reason"] == "guardrail_halt"
    assert end["guardrail"]["tool_name"] == MCP_TOOL
    assert end["guardrail"]["count"] >= 2
    assert "123" not in json.dumps(end["guardrail"], default=str)   # no argument values


def test_make_tool_result_message_places_notice_after_wrapper():
    msg = make_tool_result_message(MCP_TOOL, LONG_ERROR, "c1", runtime_notice="[Tool loop warning: x]")
    content = msg["content"]
    assert content.endswith(f"{CLOSE}\n\n[Tool loop warning: x]")


def test_make_tool_result_message_notice_on_multimodal_list():
    parts = [{"type": "text", "text": "a screenshot follows, " * 3}, {"type": "image_url", "image_url": {"url": "x"}}]
    msg = make_tool_result_message("browser_snapshot", parts, "c1", runtime_notice="NOTE")
    assert msg["content"][-1] == {"type": "text", "text": "NOTE"}
    assert msg["content"][0]["text"].startswith("<untrusted_tool_result")


def test_hermes_authored_content_is_never_wrapped():
    msg = make_tool_result_message(MCP_TOOL, LONG_ERROR, "c1", hermes_authored=True)
    assert msg["content"] == LONG_ERROR
