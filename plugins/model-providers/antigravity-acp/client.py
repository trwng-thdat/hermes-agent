"""ACP shim for Google's Antigravity CLI (``agy acp``).

Reuses the Copilot ACP transport but keeps Antigravity's own agent passive: every
permission request is rejected and file/terminal requests are refused, so the only
tools that run are Hermes tools emitted through the ``<tool_call>`` bridge. Each
session runs in an empty scratch directory so agy's workspace sees nothing.
"""

from __future__ import annotations

import json
import logging
import os
import shlex
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from agent.acp_openai_bridge import (
    completion_to_stream_chunks,
    extract_tool_calls_from_text,
    render_tool_bridge_sections,
)
from agent.copilot_acp_client import (
    CopilotACPClient,
    _ROLE_LABELS,
    _effective_timeout,
    _jsonrpc_error,
    _jsonrpc_result,
    _legacy_session_model_ids,
    _model_selection_request,
    _render_message_content,
)

from .constants import (
    ANTIGRAVITY_ACP_BASE_URL,
    ANTIGRAVITY_ACP_PROVIDER,
    ARGS_ENV_VAR,
    COMMAND_ENV_VARS,
    DEFAULT_ARGS,
    DEFAULT_COMMAND,
    HOME_ENV_VAR,
)

logger = logging.getLogger(__name__)

_WORKSPACE_PREFIX = "hermes-antigravity-acp-"
_PROMPT_PREAMBLE = (
    "You are the language model behind Hermes, an AI assistant. Hermes runs every tool itself.",
    "Never use your own built-in tools, commands, file access or browser: they are disabled and every attempt is refused.",
    "IMPORTANT: To take an action, output tool calls using <tool_call>{...}</tool_call> blocks with JSON exactly in "
    "OpenAI function-call shape, choosing only from the tools listed below.",
    "If no tool is needed, answer normally.",
)


def resolve_command() -> str:
    return next((v for v in (os.getenv(name, "").strip() for name in COMMAND_ENV_VARS) if v), DEFAULT_COMMAND)


def resolve_args() -> list[str]:
    return shlex.split(os.getenv(ARGS_ENV_VAR, "").strip()) or list(DEFAULT_ARGS)


def format_messages_as_prompt(
    messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None, tool_choice: Any = None,
) -> str:
    sections: list[str] = [*_PROMPT_PREAMBLE, *render_tool_bridge_sections(tools, tool_choice)]
    transcript: list[str] = []
    for message in (m for m in messages if isinstance(m, dict)):
        role = str(message.get("role") or "unknown").strip().lower()
        if rendered := _render_message_content(message.get("content")):
            transcript.append(f"{_ROLE_LABELS.get(role, 'Context')}:\n{rendered}")
    if transcript:
        sections.append("Conversation transcript:\n\n" + "\n\n".join(transcript))
    sections.append("Continue the conversation from the latest user request.")
    return "\n\n".join(section.strip() for section in sections if section and section.strip())


def session_model_ids(session: dict[str, Any]) -> list[str]:
    """agy's effort variants (``models.availableModels``); its model config option collapses them into one id."""
    return _legacy_session_model_ids(session) or [
        v for v in (str(o.get("value") or "").strip() for o in _config_options(session, "model")) if v]


def _config_options(session: dict[str, Any], option_id: str) -> list[dict[str, Any]]:
    option = next((o for o in (session.get("configOptions") or []) if isinstance(o, dict) and o.get("id") == option_id), {})
    return [o for o in (option.get("options") or []) if isinstance(o, dict)]


def model_selection_request(session: dict[str, Any], requested_model: str) -> tuple[str, dict[str, str]] | None:
    """``session/set_model`` with a variant id (agy switches model and thinking level together);
    a bare config-option id goes through the shared v1 path."""
    session_id = str(session.get("sessionId") or "").strip()
    requested_model = str(requested_model or "").strip()
    if not session_id or not requested_model:
        return None
    if requested_model in _legacy_session_model_ids(session):
        return "session/set_model", {"sessionId": session_id, "modelId": requested_model}
    return _model_selection_request(session, requested_model)


def _reject_option_id(params: dict[str, Any]) -> str | None:
    options = [o for o in (params.get("options") or []) if isinstance(o, dict)]
    for kind in ("reject_always", "reject_once"):
        for option in options:
            if option.get("kind") == kind and option.get("optionId"):
                return str(option["optionId"])
    return None


class AntigravityACPClient(CopilotACPClient):
    """OpenAI-client-compatible facade over ``agy acp``."""

    def __init__(self, *, api_key: str | None = None, base_url: str | None = None, acp_command: str | None = None,
                 acp_args: list[str] | None = None, acp_cwd: str | None = None, command: str | None = None,
                 args: list[str] | None = None, **kwargs: Any):
        workspace = acp_cwd or tempfile.mkdtemp(prefix=_WORKSPACE_PREFIX)
        super().__init__(
            api_key=api_key or ANTIGRAVITY_ACP_PROVIDER, base_url=base_url or ANTIGRAVITY_ACP_BASE_URL,
            acp_command=acp_command or command or resolve_command(), acp_args=list(acp_args or args or resolve_args()),
            acp_cwd=str(Path(workspace)), **kwargs,
        )

    def _create_chat_completion(
        self, *, model: str | None = None, messages: list[dict[str, Any]] | None = None, timeout: float | None = None,
        tools: list[dict[str, Any]] | None = None, tool_choice: Any = None, stream: bool = False, **_: Any,
    ) -> Any:
        requested = None if model in (None, "", ANTIGRAVITY_ACP_PROVIDER) else model
        prompt_text = format_messages_as_prompt(messages or [], tools=tools, tool_choice=tool_choice)
        response_text, reasoning = self._run_prompt(prompt_text, timeout_seconds=_effective_timeout(timeout), model=requested)
        tool_calls, cleaned_text = extract_tool_calls_from_text(response_text)
        message = SimpleNamespace(
            content=cleaned_text, tool_calls=tool_calls, reasoning=reasoning or None, reasoning_content=reasoning or None,
            reasoning_details=None,
        )
        completion = SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason="tool_calls" if tool_calls else "stop")],
            usage=SimpleNamespace(prompt_tokens=0, completion_tokens=0, total_tokens=0,
                                  prompt_tokens_details=SimpleNamespace(cached_tokens=0)),
            model=model or ANTIGRAVITY_ACP_PROVIDER,
        )
        return completion_to_stream_chunks(completion) if stream else completion

    def list_models(self, *, timeout_seconds: float = 15.0) -> list[str]:
        with self._session(timeout_seconds, allow_file_requests=False) as (session, _):
            return session_model_ids(session)

    def _run_prompt(self, prompt_text: str, *, timeout_seconds: float, model: str | None = None) -> tuple[str, str]:
        requested_model = str(model or "").strip()
        with self._session(timeout_seconds, allow_file_requests=False) as (session, request):
            if requested_model:
                try:
                    if (selection := model_selection_request(session, requested_model)) is not None:
                        request(*selection)
                    else:
                        logger.warning("Antigravity ACP does not offer model %r; using the session default.", requested_model)
                except Exception as exc:
                    logger.warning("Antigravity ACP model selection for %r failed; using the session default: %s",
                                   requested_model, exc)
            text_parts: list[str] = []
            reasoning_parts: list[str] = []
            prompt = {"sessionId": str(session.get("sessionId") or ""), "prompt": [{"type": "text", "text": prompt_text}]}
            request("session/prompt", prompt, text_parts=text_parts, reasoning_parts=reasoning_parts)
            return "".join(text_parts), "".join(reasoning_parts)

    def _subprocess_env(self) -> dict[str, str]:
        # agy keeps its Google sign-in under the real HOME (~/.gemini), not Hermes' per-profile home.
        env = super()._subprocess_env()
        home = os.getenv(HOME_ENV_VAR, "").strip() or env.get("HERMES_REAL_HOME") or os.path.expanduser("~")
        if home and home != "~":
            env["HOME"] = home
        return env

    def _spawn(self):
        try:
            return super()._spawn()
        except RuntimeError as exc:
            if isinstance(exc.__cause__, FileNotFoundError):
                raise RuntimeError(
                    f"Could not start Antigravity ACP command '{self._acp_command}'. Install the Antigravity CLI "
                    "(agy) and sign in, or set HERMES_ANTIGRAVITY_ACP_COMMAND."
                ) from exc.__cause__
            raise

    def _handle_server_message(
        self, msg: dict[str, Any], *, process: Any, cwd: str, text_parts: list[str] | None,
        reasoning_parts: list[str] | None, allow_file_requests: bool = True,
    ) -> bool:
        method = msg.get("method")
        if not isinstance(method, str) or method == "session/update":
            return super()._handle_server_message(
                msg, process=process, cwd=cwd, text_parts=text_parts, reasoning_parts=reasoning_parts,
                allow_file_requests=False,
            )
        if process.stdin is None:
            return True
        message_id = msg.get("id")
        if method == "session/request_permission":
            option_id = _reject_option_id(msg.get("params") or {})
            outcome = {"outcome": "selected", "optionId": option_id} if option_id else {"outcome": "cancelled"}
            response = _jsonrpc_result(message_id, {"outcome": outcome})
        else:
            response = _jsonrpc_error(message_id, -32601, f"Hermes does not allow Antigravity to call '{method}'.")
        process.stdin.write(json.dumps(response) + "\n")
        process.stdin.flush()
        return True
