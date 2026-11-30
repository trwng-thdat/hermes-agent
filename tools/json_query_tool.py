#!/usr/bin/env python3
"""Query a tool result that was too large for the context and was stored as a file.

When a tool result exceeds ``tool_result_context.max_chars`` Hermes writes it under
``HERMES_HOME/artifacts/tool-results`` and hands the model a short reference
(tools/tool_result_artifacts.py). Reading a 50 KB JSON document back with read_file
is slow and lossy, and cron steps have no code execution, so this tool answers the
usual questions in one call: how many items, how many per value of a field, which
items match, and only the fields that matter. Read-only, and limited to that folder.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, List, Optional

from tools.path_security import validate_within_dir
from tools.registry import registry, tool_error, tool_result
from tools import tool_result_artifacts
from tools.tool_result_artifacts import decode_json_payload

_MAX_FILE_BYTES = 20 * 1024 * 1024
_DEFAULT_LIMIT = 20
_MAX_LIMIT = 200
_MAX_GROUPS = 50
_MAX_OUTPUT_CHARS = 20_000
_MISSING = object()
_OPS = ("eq", "ne", "contains", "in", "exists", "missing", "gt", "gte", "lt", "lte")


def _get(value: Any, dotted: str) -> Any:
    """Follow a dot path ("result.items.0.name"); a numeric segment indexes a list."""
    if not dotted:
        return value
    current = value
    for segment in dotted.split("."):
        if isinstance(current, dict) and segment in current:
            current = current[segment]
        elif isinstance(current, list) and segment.lstrip("-").isdigit():
            index = int(segment)
            if -len(current) <= index < len(current):
                current = current[index]
            else:
                return _MISSING
        else:
            return _MISSING
    return current


def _number(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value))
    except (TypeError, ValueError):
        return None


def _matches(item: Any, condition: dict) -> bool:
    op = condition.get("op", "eq")
    actual = _get(item, str(condition.get("field", "")))
    expected = condition.get("value")
    if op == "exists":
        return actual is not _MISSING and actual is not None
    if op == "missing":
        return actual is _MISSING or actual is None
    if actual is _MISSING:
        return False
    if op == "eq":
        return actual == expected or str(actual) == str(expected)
    if op == "ne":
        return not (actual == expected or str(actual) == str(expected))
    if op == "contains":
        if isinstance(actual, list):
            return any(str(expected).lower() == str(entry).lower() for entry in actual)
        return str(expected).lower() in str(actual).lower()
    if op == "in":
        options = expected if isinstance(expected, list) else [expected]
        return any(actual == option or str(actual) == str(option) for option in options)
    left, right = _number(actual), _number(expected)
    if left is None or right is None:
        # ISO timestamps and other strings compare lexically.
        left, right = str(actual), str(expected)
    return {"gt": left > right, "gte": left >= right, "lt": left < right, "lte": left <= right}[op]


def _group_key(value: Any) -> str:
    if value is _MISSING or value is None:
        return "(missing)"
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


def _project(item: Any, fields: List[str]) -> Any:
    if not fields:
        return item
    picked = {}
    for field in fields:
        value = _get(item, field)
        picked[field] = None if value is _MISSING else value
    return picked


def _resolve_artifact(raw_path: str) -> tuple[Optional[Path], Optional[str]]:
    if not raw_path:
        return None, "path is required: pass the artifactRef of a stored tool result"
    root = tool_result_artifacts._artifact_root()
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = root / path
    problem = validate_within_dir(path, root)
    if problem:
        return None, f"json_query only reads stored tool results under {root}: {problem}"
    if not path.is_file():
        return None, f"No stored tool result at {path}"
    if path.stat().st_size > _MAX_FILE_BYTES:
        return None, f"{path.name} is larger than {_MAX_FILE_BYTES // (1024 * 1024)} MB"
    return path, None


def _bounded(payload: dict) -> str:
    """Drop items from the end until the answer fits the output budget."""
    text = tool_result(payload)
    items = payload.get("items")
    while len(text) > _MAX_OUTPUT_CHARS and isinstance(items, list) and items:
        items.pop()
        payload["truncated"] = True
        payload["returned"] = len(items)
        text = tool_result(payload)
    return text


def json_query(
    path: str,
    select: str = "",
    where: Optional[List[dict]] = None,
    group_by: Optional[List[str]] = None,
    fields: Optional[List[str]] = None,
    count_only: bool = False,
    limit: int = _DEFAULT_LIMIT,
    offset: int = 0,
) -> str:
    resolved, problem = _resolve_artifact(path)
    if problem:
        return tool_error(problem)
    data = decode_json_payload(resolved.read_text(encoding="utf-8", errors="replace"))
    if data is None:
        return tool_error(f"{resolved.name} is not a JSON object or array; use read_file instead")

    target = _get(data, select)
    if target is _MISSING:
        return tool_error(f'select "{select}" does not exist in this document')
    conditions = [c for c in (where or []) if isinstance(c, dict)]
    for condition in conditions:
        if condition.get("op", "eq") not in _OPS:
            return tool_error(f'Unknown op "{condition.get("op")}"; use one of {", ".join(_OPS)}')

    if not isinstance(target, list):
        # An object (or scalar): return it, narrowed to the requested fields.
        return _bounded({"select": select, "type": type(target).__name__, "value": _project(target, fields or [])})

    matched = [item for item in target if all(_matches(item, c) for c in conditions)]
    payload: dict = {"select": select, "total": len(target), "matched": len(matched)}
    if group_by:
        counts = Counter(tuple(_group_key(_get(item, field)) for field in group_by) for item in matched)
        groups = [
            {**dict(zip(group_by, key)), "count": count}
            for key, count in counts.most_common(_MAX_GROUPS)
        ]
        payload["groups"] = groups
        if len(counts) > _MAX_GROUPS:
            payload["more_groups"] = len(counts) - _MAX_GROUPS
    if not count_only and (not group_by or fields):
        start = max(0, int(offset or 0))
        size = max(1, min(int(limit or _DEFAULT_LIMIT), _MAX_LIMIT))
        page = matched[start:start + size]
        payload["offset"] = start
        payload["items"] = [_project(item, fields or []) for item in page]
        payload["returned"] = len(page)
        if start + size < len(matched):
            payload["next_offset"] = start + size
    return _bounded(payload)


JSON_QUERY_SCHEMA = {
    "name": "json_query",
    "description": (
        "Count, group, filter or pick fields in a large JSON tool result that was stored as a file "
        "(its artifactRef). Use it instead of reading the file with read_file. `select` is the dot path "
        "of the list to work on (e.g. \"result.items\"; see the shape in the stored-result notice). "
        "Examples: number per value -> group_by [\"outcome\"]; how many match -> where + count_only; "
        "a few fields of matching items -> where + fields. Returns {total, matched, groups?, items?}. "
        "Read-only; only reads files under the stored tool results folder."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "artifactRef of the stored tool result"},
            "select": {
                "type": "string",
                "description": "Dot path of the list (or object) to query; numbers index lists. Empty = whole document",
            },
            "where": {
                "type": "array",
                "description": "Conditions on each item, all must hold",
                "items": {
                    "type": "object",
                    "properties": {
                        "field": {"type": "string", "description": "Dot path inside the item"},
                        "op": {"type": "string", "enum": list(_OPS)},
                        "value": {"description": "Value to compare with; a list for \"in\""},
                    },
                    "required": ["field", "op"],
                },
            },
            "group_by": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Dot paths inside the item; returns the count per value (top 50)",
            },
            "fields": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Only these dot paths of each returned item",
            },
            "count_only": {"type": "boolean", "description": "Return counts only, no items"},
            "limit": {"type": "integer", "description": f"Items per page, at most {_MAX_LIMIT} (default {_DEFAULT_LIMIT})"},
            "offset": {"type": "integer", "description": "Skip this many matching items (next_offset of the previous call)"},
        },
        "required": ["path"],
    },
}


def _handle_json_query(args, **kw):
    return json_query(
        path=str(args.get("path") or ""),
        select=str(args.get("select") or ""),
        where=args.get("where") if isinstance(args.get("where"), list) else None,
        group_by=args.get("group_by") if isinstance(args.get("group_by"), list) else None,
        fields=args.get("fields") if isinstance(args.get("fields"), list) else None,
        count_only=bool(args.get("count_only")),
        limit=args.get("limit") or _DEFAULT_LIMIT,
        offset=args.get("offset") or 0,
    )


registry.register(
    name="json_query",
    toolset="file",
    schema=JSON_QUERY_SCHEMA,
    handler=_handle_json_query,
    emoji="🧮",
    max_result_size_chars=_MAX_OUTPUT_CHARS * 2,
)
