"""Read-only MCP tools inside the execute_code sandbox.

``code_execution.mcp_tools`` lists exact registered MCP tool names (``mcp__<server>__<tool>``)
that sandbox scripts may call. A listed tool is exposed only when it is registered right now,
belongs to an MCP server, and its server annotated it ``readOnlyHint: true`` at discovery —
anything else is dropped with a warning, so a config typo or a write tool never reaches the
sandbox. Writes keep going through normal (judged, approved) tool calls.

Selection reads the registry, not the session's ``enabled_tools``: Tool Search defers MCP tools,
so they are missing from the model-facing tool set even when the profile has them enabled.
The schema lists names and one-line summaries only; ``describe(name)`` inside the sandbox
prints a tool's parameters, so a long parameter list costs tokens only when the script needs it.
"""

import json
import logging
from typing import Dict, Iterable, List

logger = logging.getLogger("tools.code_execution_tool")

_SUMMARY_MAX_CHARS = 100
_DOC_MAX_CHARS = 600


def _configured_names() -> List[str]:
    from tools.code_execution_tool import _load_config
    raw = _load_config().get("mcp_tools") or []
    if not isinstance(raw, (list, tuple)):
        logger.warning("code_execution.mcp_tools is %r, expected a list of tool names; ignoring", raw)
        return []
    return [str(n).strip() for n in raw if str(n).strip()]


def _mcp_server_for(name: str):
    from tools.mcp_tool_common import _core
    with _core._lock:
        return _core._mcp_tool_server_names.get(name)


def _is_read_only(server_name: str, registered_name: str) -> bool:
    """True when discovery recorded readOnlyHint=True for the raw tool behind *registered_name*.
    Hints are keyed by the raw MCP name, so map each raw name to its registry name and compare."""
    from tools.mcp_tool_common import _core
    from tools.mcp_tool_schema import mcp_prefixed_tool_name
    from tools.mcp_tool_scope import _resolve_server_key
    key = _resolve_server_key(server_name)  # takes the lock itself
    with _core._lock:
        hints = dict(_core._tool_read_only_hints.get(key, {}))
    return any(ok is True and mcp_prefixed_tool_name(server_name, raw) == registered_name
               for raw, ok in hints.items())


def sandbox_mcp_tools() -> Dict[str, dict]:
    """``{registered_name: schema}`` for configured tools that are registered, MCP and read-only."""
    names = _configured_names()
    if not names:
        return {}
    from tools.registry import registry
    out: Dict[str, dict] = {}
    for name in names:
        schema = registry.get_schema(name)
        server = _mcp_server_for(name) if schema else None
        if not schema or not server:
            logger.warning("code_execution.mcp_tools: %r is not a registered MCP tool; skipped", name)
            continue
        if not _is_read_only(server, name):
            logger.warning("code_execution.mcp_tools: %r is not annotated readOnlyHint=true; skipped "
                           "(only read tools may run inside execute_code)", name)
            continue
        out[name] = schema
    return out


def python_names(registered_names: Iterable[str]) -> Dict[str, str]:
    """``{registered_name: python_identifier}`` — the bare tool part when it is unique and does not
    shadow a built-in sandbox stub or helper, else the full registered name."""
    from tools.code_execution_tool import _TOOL_STUBS
    reserved = set(_TOOL_STUBS) | {"json_parse", "shell_quote", "retry", "describe"}
    names = sorted(set(registered_names))
    bare = {n: n.split("__", 2)[-1] for n in names}
    counts: Dict[str, int] = {}
    for b in bare.values():
        counts[b] = counts.get(b, 0) + 1
    out = {}
    for n in names:
        b = bare[n]
        ok = b.isidentifier() and counts[b] == 1 and b not in reserved
        out[n] = b if ok else n
    return out


def _summary(schema: dict, limit: int = _SUMMARY_MAX_CHARS) -> str:
    text = " ".join(str(schema.get("description") or "").split())
    first = text.split(". ")[0]
    return first if len(first) <= limit else first[:limit - 1].rstrip() + "…"


def _param_lines(schema: dict) -> List[str]:
    params = schema.get("parameters") or {}
    required = set(params.get("required") or [])
    lines = []
    for key, spec in (params.get("properties") or {}).items():
        spec = spec if isinstance(spec, dict) else {}
        kind = spec.get("type") or "any"
        if isinstance(kind, list):
            kind = "|".join(str(k) for k in kind)
        desc = " ".join(str(spec.get("description") or "").split())[:120]
        flag = "required" if key in required else "optional"
        lines.append(f"{key} ({kind}, {flag})" + (f": {desc}" if desc else ""))
    return lines


def stub_source(registered_names: Iterable[str]) -> str:
    """Python source appended to hermes_tools.py: one ``def`` per tool (keyword arguments only,
    forwarded verbatim over RPC) plus ``describe()``. Relies on the header's ``json`` and ``_call``."""
    from tools.registry import registry
    names = sorted(n for n in set(registered_names) if registry.get_schema(n))
    if not names:
        return ""
    py = python_names(names)
    catalog = {}
    defs = []
    for name in names:
        schema = registry.get_schema(name) or {}
        params = _param_lines(schema)
        catalog[py[name]] = {"tool": name, "summary": _summary(schema, 300), "params": params}
        doc = (_summary(schema, 300) + ("\n    Params: " + "; ".join(params) if params else ""))[:_DOC_MAX_CHARS]
        doc = doc.replace("\\", "\\\\").replace('"""', "'''")
        defs.append(f'def {py[name]}(**kwargs):\n    """{doc}"""\n    return _mcp_result(_call({name!r}, kwargs))\n')
    catalog_literal = json.dumps(json.dumps(catalog, ensure_ascii=False))
    return (
        "\n# ---- read-only MCP tools (code_execution.mcp_tools) ----\n\n"
        f"_MCP_TOOLS = json.loads({catalog_literal})\n\n"
        "def _mcp_result(raw):\n"
        "    # MCP results arrive as {'result': <text>}; hand back the parsed payload when the text is JSON.\n"
        "    if isinstance(raw, dict) and set(raw) == {'result'} and isinstance(raw['result'], str):\n"
        "        try:\n"
        "            return json.loads(raw['result'])\n"
        "        except ValueError:\n"
        "            return raw['result']\n"
        "    return raw\n\n"
        "def describe(name=None):\n"
        '    """Parameters of one MCP tool (or every MCP tool when name is None), as text."""\n'
        "    keys = [name] if name else sorted(_MCP_TOOLS)\n"
        "    out = []\n"
        "    for k in keys:\n"
        "        t = _MCP_TOOLS.get(k)\n"
        "        if t is None:\n"
        "            out.append(f\"{k}: unknown; available: {', '.join(sorted(_MCP_TOOLS))}\")\n"
        "            continue\n"
        "        out.append(k + '(**kwargs) - ' + t['summary'])\n"
        "        out.extend('    ' + p for p in t['params'] or ['(no parameters)'])\n"
        "    return '\\n'.join(out)\n\n"
        + "\n".join(defs)
    )


def schema_doc(registered_names: Iterable[str]) -> str:
    """Names-only section for the execute_code description (empty when no MCP tool is exposed)."""
    from tools.registry import registry
    names = sorted(n for n in set(registered_names) if registry.get_schema(n))
    if not names:
        return ""
    py = python_names(names)
    lines = [f"  {py[n]}(**kwargs) — {_summary(registry.get_schema(n) or {})}" for n in names]
    example = f"describe, {py[names[0]]}"
    return (f"Read-only MCP tools, imported like the others (`from hermes_tools import {example}`). "
            "Keyword arguments only; each returns the tool's parsed JSON payload (its text when not JSON, "
            "a dict with 'error' on failure). print(describe('name')) shows a tool's parameters:\n"
            + "\n".join(lines))
