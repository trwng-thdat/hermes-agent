"""``POST /v1/sandbox/exec``: run Python in a profile's code sandbox without an agent turn.

The Claw backend replays a workflow step's stored script here instead of asking the agent
to retype it on every run. It is the agent's own ``execute_code``: same docker sandbox,
same MCP allow-list and write budget, same ``set_dry_run``. Only the profile's configured
MCP tools are exposed to the script, never the terminal or file tools.

Body: ``{"code": str, "profile": str?, "user_id": str?, "acting_account_id": str?}``.
On the default listener the owner key may name any served profile in ``profile``; a
``/p/<profile>/`` URL runs in that profile, and a different ``profile`` in the body is
refused. The response is ``execute_code``'s JSON result.
"""

import asyncio
import contextvars
import json
import logging
import threading
from typing import Any, Dict, Optional

try:
    from aiohttp import web
except ImportError:
    web = None  # type: ignore[assignment]


logger = logging.getLogger("gateway.platforms.api_server")

# The script is shipped to the container as one base64 shell argument (Linux caps a
# single argument at 128 KiB), so stay well under it.
MAX_CODE_BYTES = 90_000
MAX_ID_LEN = 256
# A non-empty allow-list naming no sandbox built-in: the script sees only MCP tools.
_MCP_ONLY = ["execute_code"]
# Longest a call waits for MCP discovery of the servers its sandbox tools need.
_DISCOVERY_WAIT_S = 30

# One kernel per profile, reset per call; two steps of one profile never share it at once.
_PROFILE_LOCKS: Dict[str, threading.Lock] = {}
_PROFILE_LOCKS_GUARD = threading.Lock()


def _profile_lock(profile: str) -> threading.Lock:
    with _PROFILE_LOCKS_GUARD:
        return _PROFILE_LOCKS.setdefault(profile, threading.Lock())


def _error(status: int, code: str, message: str) -> "web.Response":
    return web.json_response({"error": {"message": message, "code": code}}, status=status)


def _served_profiles() -> Optional[set]:
    try:
        from hermes_cli.profiles import profiles_to_serve
        return {name for name, _ in profiles_to_serve(multiplex=True)}
    except Exception as exc:
        logger.warning("sandbox exec: listing served profiles failed: %s", type(exc).__name__)
        return None


def _server_of(tool_name: str) -> Optional[str]:
    """``helpdesk`` for ``mcp__helpdesk__get_crm_deal``."""
    if not tool_name.startswith("mcp__"):
        return None
    server = tool_name[len("mcp__"):].split("__", 1)[0]
    return server or None


def _ensure_mcp_tools(key: str, missing: list) -> None:
    """Connect the MCP servers behind *missing* sandbox tools before the script reaches for them,
    the way a cron job discovers before each run (``cron.scheduler._init_cron_mcp_tools``). The
    gateway discovers only at startup, so a server that was not up then never reached this
    sandbox: its tools were missing from ``hermes_tools`` while cron turns still had them.

    Only the servers the sandbox needs are retried (a broken unrelated server would cost up to
    its 120 s connect wait on every call), and the wait is bounded: discovery runs on its own
    thread, in this request's profile scope, and the script goes ahead with what is registered
    once ``_DISCOVERY_WAIT_S`` passes, so a hung connect never holds the profile lock."""
    servers = sorted({s for s in (_server_of(n) for n in missing) if s})
    if not servers:
        return
    done = threading.Event()

    def _discover() -> None:
        try:
            from tools.mcp_tool_discovery import discover_mcp_tools
            discover_mcp_tools(allowed_mcp_names=servers)
        except Exception as exc:
            logger.warning("sandbox exec for profile %r: MCP discovery failed: %s", key, type(exc).__name__)
        finally:
            done.set()

    context = contextvars.copy_context()
    threading.Thread(target=context.run, args=(_discover,), daemon=True,
                     name=f"sandbox-exec-discover:{key}").start()
    if not done.wait(_DISCOVERY_WAIT_S):
        logger.warning("sandbox exec for profile %r: MCP discovery of %s still running after %ss; "
                       "running the script with the tools registered now", key, ", ".join(servers),
                       _DISCOVERY_WAIT_S)


def _missing_mcp_tools() -> list:
    """Configured sandbox MCP tools (``code_execution.mcp_tools`` / ``mcp_write_tools``) that the
    script could not see: unregistered, or a read tool without readOnlyHint."""
    try:
        from tools.code_execution_mcp import _configured_names, sandbox_mcp_tools
        configured = set(_configured_names()) | set(_configured_names("mcp_write_tools"))
        return sorted(configured - set(sandbox_mcp_tools()))
    except Exception as exc:
        logger.warning("sandbox exec: listing missing MCP tools failed: %s", type(exc).__name__)
        return []


def _text(body: dict, key: str) -> str:
    value = body.get(key)
    return value.strip()[:MAX_ID_LEN] if isinstance(value, str) else ""


def _http_routes(adapter) -> list:
    async def handle(request: "web.Request") -> "web.Response":
        return await _handle_sandbox_exec(adapter, request)

    return [("POST", "/v1/sandbox/exec", handle)]


async def _handle_sandbox_exec(adapter, request: "web.Request") -> "web.Response":
    # A response is an (empty) MutableMapping, so test it against None, never for truth.
    auth_error = adapter._check_auth(request)
    if auth_error is not None:
        return auth_error
    draining = adapter._draining_response()
    if draining is not None:
        return draining
    try:
        body = await request.json()
    except Exception:
        return _error(400, "invalid_json", "Body must be a JSON object")
    if not isinstance(body, dict):
        return _error(400, "invalid_json", "Body must be a JSON object")
    code = body.get("code")
    if not isinstance(code, str) or not code.strip():
        return _error(400, "missing_code", "code must be a non-empty string")
    if len(code.encode("utf-8")) > MAX_CODE_BYTES:
        return _error(413, "code_too_large", f"code is over {MAX_CODE_BYTES} bytes")

    from gateway.platforms.api_server import _api_request_profile
    url_profile = _api_request_profile.get() or None
    named = _text(body, "profile") or None
    if url_profile and named and named != url_profile:
        return _error(400, "profile_mismatch", "profile differs from the /p/<profile>/ prefix")
    profile = url_profile or named
    if profile and not url_profile and profile != "default":
        served = _served_profiles()
        if served is None or profile not in served:
            return _error(404, "unknown_profile", "Unknown or unconfigured profile")
    if profile == "default":
        profile = None

    user_id = _text(body, "user_id")
    acting_account_id = _text(body, "acting_account_id")
    key = profile or "default"

    def _run() -> tuple:
        from gateway.session_context import clear_session_vars, set_session_vars
        from tools.code_execution_tool import execute_code
        with _profile_lock(key), adapter._profile_scope(profile):
            missing = _missing_mcp_tools()
            if missing:
                _ensure_mcp_tools(key, missing)
                missing = _missing_mcp_tools()
            if missing:
                logger.warning("sandbox exec for profile %r: %d configured MCP tool(s) unavailable: %s",
                               key, len(missing), ", ".join(missing[:10]))
            tokens = set_session_vars(
                platform="api_server", user_id=user_id, profile=profile or "",
                acting_account_id=acting_account_id)
            try:
                raw = execute_code(code=code, task_id=f"sandbox-exec:{key}", enabled_tools=_MCP_ONLY, reset=True)
            finally:
                clear_session_vars(tokens)
            return raw, missing

    try:
        raw, missing = await asyncio.get_running_loop().run_in_executor(None, _run)
    except Exception as exc:
        logger.warning("sandbox exec for profile %r failed: %s", key, type(exc).__name__)
        return _error(500, "sandbox_failed", f"Sandbox run failed: {type(exc).__name__}")
    try:
        result: Any = json.loads(raw)
    except (TypeError, ValueError):
        result = {"status": "error", "error": "execute_code returned no JSON", "output": str(raw)[:2000]}
    if not isinstance(result, dict):
        result = {"status": "error", "error": "execute_code returned no object"}
    if missing:
        result["mcp_missing"] = missing
    return web.json_response(result)
