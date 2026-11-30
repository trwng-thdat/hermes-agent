"""Keep oversized tool results out of the active model context.

The full result is written beneath HERMES_HOME and the model receives a
bounded preview plus a local reference it can page through with read_file.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any


DEFAULT_MAX_CONTEXT_CHARS = 12_000
DEFAULT_PREVIEW_CHARS = 3_000
# Stored results are only needed by the turn that made them and for debugging afterwards.
DEFAULT_RETENTION_DAYS = 3
# Sweep at most this often per artifacts folder; the sweep runs inline after a write.
_PRUNE_INTERVAL_SECONDS = 3_600
_PRUNE_MARKER = ".last-prune"


def _positive_int(value: Any, default: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed > 0 else default


def _load_limits() -> tuple[bool, int, int]:
    try:
        from hermes_cli.config import load_config

        config = load_config() or {}
        raw = config.get("tool_result_context") or {}
    except Exception:
        raw = {}
    if not isinstance(raw, dict):
        raw = {}
    enabled = raw.get("enabled", True) is not False
    max_chars = _positive_int(
        raw.get("max_chars"), DEFAULT_MAX_CONTEXT_CHARS
    )
    preview_chars = min(
        max_chars,
        _positive_int(raw.get("preview_chars"), DEFAULT_PREVIEW_CHARS),
    )
    return enabled, max_chars, preview_chars


def _load_retention_days() -> float:
    """``tool_result_context.retention_days``: days a stored result is kept; 0 keeps them forever."""
    try:
        from hermes_cli.config import load_config

        raw = (load_config() or {}).get("tool_result_context") or {}
    except Exception:
        raw = {}
    value = raw.get("retention_days", DEFAULT_RETENTION_DAYS) if isinstance(raw, dict) else DEFAULT_RETENTION_DAYS
    try:
        days = float(value)
    except (TypeError, ValueError):
        return DEFAULT_RETENTION_DAYS
    return days if days >= 0 else DEFAULT_RETENTION_DAYS


def prune_old_artifacts(root: Path, retention_days: float, *, now: float | None = None, force: bool = False) -> int:
    """Delete the per-session folders (and loose files) under *root* untouched for *retention_days*.
    Runs at most once an hour per root unless *force*; returns how many entries were removed. A
    folder's mtime moves whenever a result is written into it, so a session still in use is kept."""
    if retention_days <= 0 or not root.is_dir():
        return 0
    now = time.time() if now is None else now
    marker = root / _PRUNE_MARKER
    try:
        if not force and now - marker.stat().st_mtime < _PRUNE_INTERVAL_SECONDS:
            return 0
    except OSError:
        pass
    try:
        marker.touch()
        os.utime(marker, (now, now))
    except OSError:
        return 0
    cutoff = now - retention_days * 86_400
    removed = 0
    for entry in root.iterdir():
        if entry.name == _PRUNE_MARKER:
            continue
        try:
            if entry.stat().st_mtime >= cutoff:
                continue
            if entry.is_dir() and not entry.is_symlink():
                shutil.rmtree(entry, ignore_errors=True)
            else:
                entry.unlink()
            removed += 1
        except OSError:
            continue
    return removed


def _safe_segment(value: str, fallback: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "-", value or "").strip("-._")
    return (cleaned[:80] or fallback)


def _artifact_root() -> Path:
    try:
        from hermes_constants import get_hermes_home

        return Path(get_hermes_home()) / "artifacts" / "tool-results"
    except Exception:
        return Path(tempfile.gettempdir()) / "hermes-tool-results"


def _looks_like_error(result: str) -> bool:
    try:
        parsed = json.loads(result)
    except (TypeError, ValueError):
        return False
    if not isinstance(parsed, dict):
        return False
    try:
        http_status = int(parsed.get("httpStatus") or 0)
    except (TypeError, ValueError):
        http_status = 0
    return (
        parsed.get("success") is False
        or bool(parsed.get("error"))
        or http_status >= 400
    )


def externalize_large_tool_result(
    *,
    tool_name: str,
    result: Any,
    session_id: str = "",
    task_id: str = "",
    tool_call_id: str = "",
) -> Any:
    """Return a bounded structured reference when ``result`` is oversized."""
    if not isinstance(result, str):
        return result
    enabled, max_chars, preview_chars = _load_limits()
    if not enabled or len(result) <= max_chars or _looks_like_error(result):
        return result

    digest = hashlib.sha256(result.encode("utf-8", errors="replace")).hexdigest()[:16]
    owner = _safe_segment(session_id or task_id, "shared")
    call = _safe_segment(tool_call_id, digest)
    directory = _artifact_root() / owner
    parsed = decode_json_payload(result)
    # JSON is stored pretty-printed so read_file offset/limit and search_files work line by line
    # (a one-line 50 KB payload is cut at read_file's per-line limit), and json_query can read it.
    stored = result if parsed is None else json.dumps(parsed, ensure_ascii=False, indent=1)
    path = directory / f"{call}-{digest}{'.json' if parsed is not None else '.txt'}"

    try:
        directory.mkdir(parents=True, exist_ok=True)
        try:
            directory.chmod(0o700)
        except OSError:
            pass
        fd, temporary = tempfile.mkstemp(prefix=".tool-result-", dir=directory)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(stored)
            os.replace(temporary, path)
            try:
                path.chmod(0o600)
            except OSError:
                pass
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
    except OSError:
        return result

    try:
        prune_old_artifacts(_artifact_root(), _load_retention_days())
    except Exception:
        pass

    if parsed is not None:
        return json.dumps(
            {
                "success": True,
                "tool": tool_name,
                "externalized": True,
                "format": "json",
                "originalChars": len(result),
                "storedLines": stored.count('\n') + 1,
                "sha256": digest,
                "artifactRef": str(path),
                "shape": json_shape(parsed, budget=preview_chars),
                "nextAction": (
                    "The full result is a JSON file at artifactRef; shape lists its keys, list lengths "
                    "and one sample item. To count, group, filter or pick fields call json_query with "
                    "path=artifactRef (e.g. select the list, group_by a field). read_file with "
                    "offset/limit and search_files also work: the file is pretty-printed, one field per line."
                ),
            },
            ensure_ascii=False,
        )

    head_chars = max(1, preview_chars * 2 // 3)
    tail_chars = max(0, preview_chars - head_chars)
    preview = result[:head_chars]
    if tail_chars:
        preview += (
            f"\n... [{len(result) - preview_chars:,} chars stored outside context] ...\n"
            + result[-tail_chars:]
        )

    return json.dumps(
        {
            "success": True,
            "tool": tool_name,
            "externalized": True,
            "originalChars": len(result),
            "sha256": digest,
            "artifactRef": str(path),
            "preview": preview,
            "nextAction": (
                "Use read_file with artifactRef and offset/limit only if more "
                "detail is required."
            ),
        },
        ensure_ascii=False,
    )


# MCP tools wrap their body as {"result": "<json text>"}; unwrap string-encoded JSON this many levels deep.
_MAX_JSON_UNWRAP_DEPTH = 3
_SHAPE_MAX_KEYS = 40
_SHAPE_SAMPLE_CHARS = 1_200


def _unwrap_json_strings(value: Any, depth: int) -> Any:
    if depth <= 0:
        return value
    if isinstance(value, str):
        text = value.strip()
        if text[:1] in ("{", "[") and text[-1:] in ("}", "]"):
            try:
                return _unwrap_json_strings(json.loads(text), depth - 1)
            except (TypeError, ValueError):
                return value
        return value
    if isinstance(value, dict):
        return {key: _unwrap_json_strings(item, depth) for key, item in value.items()}
    if isinstance(value, list):
        return [_unwrap_json_strings(item, depth) for item in value]
    return value


def decode_json_payload(text: str) -> Any:
    """The JSON value of *text* with string-encoded JSON inside it decoded, or None when it is not
    a JSON object or array."""
    stripped = text.strip()
    if stripped[:1] not in ("{", "["):
        return None
    try:
        value = json.loads(stripped)
    except (TypeError, ValueError):
        return None
    if not isinstance(value, (dict, list)):
        return None
    return _unwrap_json_strings(value, _MAX_JSON_UNWRAP_DEPTH)


def _describe(value: Any) -> Any:
    if isinstance(value, dict):
        return {"type": "object", "keys": list(value)[:_SHAPE_MAX_KEYS]}
    if isinstance(value, list):
        return {"type": "list", "length": len(value)}
    if isinstance(value, str):
        return value if len(value) <= 80 else value[:77] + "..."
    return value


def _list_shape(items: list, budget: int) -> dict:
    keys: list = []
    for item in items[:50]:
        if isinstance(item, dict):
            for key in item:
                if key not in keys:
                    keys.append(key)
    shape: dict = {"type": "list", "length": len(items)}
    if keys:
        shape["itemKeys"] = keys[:_SHAPE_MAX_KEYS]
    if items:
        sample = json.dumps(items[0], ensure_ascii=False)
        limit = max(200, min(_SHAPE_SAMPLE_CHARS, budget))
        shape["sample"] = items[0] if len(sample) <= limit else sample[: limit - 3] + "..."
    return shape


def json_shape(value: Any, *, budget: int = DEFAULT_PREVIEW_CHARS) -> Any:
    """A small map of a JSON value: object keys with their kinds, list lengths, the keys of list
    items and one sample item, so a model can see what is in a large result without reading it."""
    if isinstance(value, list):
        return _list_shape(value, budget)
    if not isinstance(value, dict):
        return _describe(value)
    shape: dict = {}
    for key in list(value)[:_SHAPE_MAX_KEYS]:
        item = value[key]
        if isinstance(item, list):
            shape[key] = _list_shape(item, budget // 2)
        elif isinstance(item, dict):
            nested = {}
            for inner_key in list(item)[:_SHAPE_MAX_KEYS]:
                inner = item[inner_key]
                nested[inner_key] = _list_shape(inner, budget // 4) if isinstance(inner, list) else _describe(inner)
            shape[key] = nested
        else:
            shape[key] = _describe(item)
    if len(value) > _SHAPE_MAX_KEYS:
        shape["..."] = f"{len(value) - _SHAPE_MAX_KEYS} more keys"
    return shape
