"""Model and thinking-level selection for an ``agy acp`` session.

agy serves one model (``gemini-4-hydrogen``) and exposes effort as the ``thought_level``
config option. ``models.availableModels`` also lists per-effort variant ids
(``gemini-4-hydrogen-low`` ...); those are accepted for configs saved before effort moved
to Hermes' reasoning setting, and resolve to the model plus that thinking level.
"""

from __future__ import annotations

from typing import Any

MODEL_OPTION_ID = "model"
THOUGHT_LEVEL_OPTION_ID = "thought_level"
DEFAULT_THOUGHT_LEVELS = ("low", "medium", "high", "xhigh")
_HIGHEST_EFFORTS = frozenset({"max", "ultra"})
_LOWEST_EFFORTS = frozenset({"minimal"})


def _option(session: dict[str, Any], option_id: str) -> dict[str, Any]:
    return next((o for o in (session.get("configOptions") or [])
                 if isinstance(o, dict) and o.get("id") == option_id), {})


def option_values(session: dict[str, Any], option_id: str) -> list[str]:
    values = (str(o.get("value") or "").strip() for o in (_option(session, option_id).get("options") or [])
              if isinstance(o, dict))
    return [v for v in values if v]


def current_value(session: dict[str, Any], option_id: str) -> str:
    return str(_option(session, option_id).get("currentValue") or "").strip()


def session_model_ids(session: dict[str, Any]) -> list[str]:
    return option_values(session, MODEL_OPTION_ID)


_advertised_thought_levels: tuple[str, ...] = ()


def remember_thought_levels(session: dict[str, Any]) -> None:
    """Keep the thinking levels agy last advertised, for the effort picker (no I/O on that path)."""
    global _advertised_thought_levels
    if levels := option_values(session, THOUGHT_LEVEL_OPTION_ID):
        _advertised_thought_levels = tuple(levels)


def thought_levels() -> tuple[str, ...]:
    return _advertised_thought_levels or DEFAULT_THOUGHT_LEVELS


def split_model(model: str | None) -> tuple[str, str]:
    """``(model, effort)``: a legacy variant id ``<model>-<level>`` becomes its base model and level."""
    model = str(model or "").strip()
    for suffix in ("xhigh", "high", "medium", "low"):
        if model.endswith(f"-{suffix}"):
            return model[: -len(suffix) - 1], suffix
    return model, ""


def thought_level_for(effort: str | None, offered: list[str]) -> str | None:
    """Hermes reasoning effort -> one of agy's offered thinking levels (ordered weakest first)."""
    effort = str(effort or "").strip().lower()
    if not effort or not offered:
        return None
    if effort in offered:
        return effort
    if effort in _HIGHEST_EFFORTS:
        return offered[-1]
    if effort in _LOWEST_EFFORTS:
        return offered[0]
    return None


def selection_requests(session: dict[str, Any], model: str | None, effort: str | None) -> list[tuple[str, dict[str, str]]]:
    """``session/set_config_option`` calls that apply *model* and *effort*; unknown values are skipped."""
    session_id = str(session.get("sessionId") or "").strip()
    if not session_id:
        return []
    base_model, legacy_effort = split_model(model)
    requests: list[tuple[str, dict[str, str]]] = []
    if base_model and base_model in session_model_ids(session) and base_model != current_value(session, MODEL_OPTION_ID):
        requests.append(_set(session_id, MODEL_OPTION_ID, base_model))
    level = thought_level_for(effort or legacy_effort, option_values(session, THOUGHT_LEVEL_OPTION_ID))
    if level and level != current_value(session, THOUGHT_LEVEL_OPTION_ID):
        requests.append(_set(session_id, THOUGHT_LEVEL_OPTION_ID, level))
    return requests


def _set(session_id: str, config_id: str, value: str) -> tuple[str, dict[str, str]]:
    return "session/set_config_option", {"sessionId": session_id, "configId": config_id, "value": value}
