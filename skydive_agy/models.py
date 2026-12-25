"""Typed action schema and parser for the desktop assistant loop."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

SUPPORTED_ACTION_TYPES = (
    "move",
    "click",
    "double_click",
    "right_click",
    "middle_click",
    "drag",
    "type_text",
    "press_keys",
    "scroll",
    "open_app",
    "highlight",
    "wait",
    "speak",
    "done",
)

ACTION_PLAN_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["spoken_response", "status_summary", "actions", "done"],
    "properties": {
        "spoken_response": {
            "type": "string",
            "description": "Concise 1-sentence response shown in the pill and optionally spoken via Windows Speech Fallback.",
        },
        "status_summary": {
            "type": "string",
            "description": "Short status line for the HUD (3-8 words).",
        },
        "done": {
            "type": "boolean",
            "description": "True when the user's request is complete or cannot proceed without user action.",
        },
        "actions": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["type"],
                "properties": {
                    "type": {"type": "string", "enum": list(SUPPORTED_ACTION_TYPES)},
                    "x": {"type": "integer"},
                    "y": {"type": "integer"},
                    "end_x": {"type": "integer"},
                    "end_y": {"type": "integer"},
                    "text": {"type": "string"},
                    "keys": {"type": "array", "items": {"type": "string"}},
                    "scroll_delta": {"type": "integer"},
                    "app_name": {"type": "string"},
                    "duration_ms": {"type": "integer"},
                    "box": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "minItems": 4,
                        "maxItems": 4,
                    },
                    "label": {"type": "string"},
                    "reason": {"type": "string"},
                    "target_window": {"type": "string"},
                    "requires_confirmation": {"type": "boolean"},
                },
            },
        },
    },
}


@dataclass(frozen=True)
class DesktopAction:
    """Single validated desktop action returned by a model adapter."""

    type: str
    x: int | None = None
    y: int | None = None
    end_x: int | None = None
    end_y: int | None = None
    text: str | None = None
    keys: tuple[str, ...] = field(default_factory=tuple)
    scroll_delta: int | None = None
    app_name: str | None = None
    duration_ms: int | None = None
    box: tuple[int, int, int, int] | None = None
    label: str = ""
    reason: str = ""
    target_window: str | None = None
    requires_confirmation: bool = False


@dataclass(frozen=True)
class AssistantStep:
    """Structured turn response from a model adapter."""

    spoken_response: str
    status_summary: str
    actions: tuple[DesktopAction, ...]
    done: bool = False


def _extract_json_object(raw: str) -> dict[str, Any]:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object for AssistantStep, got {type(data).__name__}")
    return data


def _as_optional_int(value: Any, field_name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Action field '{field_name}' must be an integer, got {value!r}")
    return int(round(value))


def _parse_action(raw: Any) -> DesktopAction:
    if not isinstance(raw, dict):
        raise ValueError(f"Each action must be an object, got {type(raw).__name__}")
    action_type = raw.get("type")
    if action_type not in SUPPORTED_ACTION_TYPES:
        raise ValueError(
            f"Unsupported action type {action_type!r}; expected one of {SUPPORTED_ACTION_TYPES}"
        )

    raw_keys = raw.get("keys")
    keys: tuple[str, ...] = ()
    if raw_keys is not None:
        if not isinstance(raw_keys, list) or not all(isinstance(k, str) and k.strip() for k in raw_keys):
            raise ValueError(f"Action field 'keys' must be a list of non-empty strings, got {raw_keys!r}")
        keys = tuple(k.strip().lower() for k in raw_keys)

    raw_box = raw.get("box")
    box: tuple[int, int, int, int] | None = None
    if raw_box is not None:
        if not isinstance(raw_box, list) or len(raw_box) != 4:
            raise ValueError(f"Action field 'box' must be [x1, y1, x2, y2], got {raw_box!r}")
        coords = [_as_optional_int(v, "box") for v in raw_box]
        box = (coords[0] or 0, coords[1] or 0, coords[2] or 0, coords[3] or 0)

    x = _as_optional_int(raw.get("x"), "x")
    y = _as_optional_int(raw.get("y"), "y")
    end_x = _as_optional_int(raw.get("end_x"), "end_x")
    end_y = _as_optional_int(raw.get("end_y"), "end_y")
    scroll_delta = _as_optional_int(raw.get("scroll_delta"), "scroll_delta")
    duration_ms = _as_optional_int(raw.get("duration_ms"), "duration_ms")

    text = raw.get("text")
    if text is not None and not isinstance(text, str):
        raise ValueError(f"Action field 'text' must be a string, got {text!r}")

    app_name = raw.get("app_name")
    if app_name is not None and not isinstance(app_name, str):
        raise ValueError(f"Action field 'app_name' must be a string, got {app_name!r}")

    label = raw.get("label", "")
    reason = raw.get("reason", "")
    if not isinstance(label, str) or not isinstance(reason, str):
        raise ValueError("Action fields 'label' and 'reason' must be strings")

    target_window = raw.get("target_window")
    if target_window is not None and not isinstance(target_window, str):
        raise ValueError(f"Action field 'target_window' must be a string, got {target_window!r}")

    req_conf = raw.get("requires_confirmation", False)
    if not isinstance(req_conf, bool):
        raise ValueError(f"Action field 'requires_confirmation' must be a bool, got {req_conf!r}")

    if action_type in ("move", "click", "double_click", "right_click", "middle_click") and (x is None or y is None):
        raise ValueError(f"Action '{action_type}' requires integer 'x' and 'y'")
    if action_type == "drag" and any(v is None for v in (x, y, end_x, end_y)):
        raise ValueError("Action 'drag' requires integer 'x', 'y', 'end_x', and 'end_y'")
    if action_type == "type_text" and text is None:
        raise ValueError("Action 'type_text' requires 'text'")
    if action_type == "press_keys" and not keys:
        raise ValueError("Action 'press_keys' requires non-empty 'keys'")
    if action_type == "scroll" and scroll_delta is None:
        raise ValueError("Action 'scroll' requires integer 'scroll_delta'")
    if action_type == "open_app" and not (app_name and app_name.strip()):
        raise ValueError("Action 'open_app' requires non-empty 'app_name'")

    return DesktopAction(
        type=action_type,
        x=x,
        y=y,
        end_x=end_x,
        end_y=end_y,
        text=text,
        keys=keys,
        scroll_delta=scroll_delta,
        app_name=app_name.strip() if app_name else None,
        duration_ms=duration_ms,
        box=box,
        label=label,
        reason=reason,
        target_window=target_window.strip() if target_window and target_window.strip() else None,
        requires_confirmation=req_conf,
    )


def parse_assistant_step(payload: dict[str, Any] | str) -> AssistantStep:
    """Validate and parse a JSON string or dict into an AssistantStep."""
    data = _extract_json_object(payload) if isinstance(payload, str) else payload
    if not isinstance(data, dict):
        raise ValueError(f"Expected dict or JSON string, got {type(payload).__name__}")

    spoken = data.get("spoken_response", "")
    status = data.get("status_summary", "")
    done = data.get("done", False)
    raw_actions = data.get("actions", [])

    if not isinstance(spoken, str):
        raise ValueError("'spoken_response' must be a string")
    if not isinstance(status, str):
        raise ValueError("'status_summary' must be a string")
    if not isinstance(done, bool):
        raise ValueError("'done' must be a bool")
    if not isinstance(raw_actions, list):
        raise ValueError("'actions' must be a list")

    actions = tuple(_parse_action(a) for a in raw_actions)
    return AssistantStep(
        spoken_response=spoken.strip(),
        status_summary=status.strip() or ("Done" if done else "Working"),
        actions=actions,
        done=done,
    )
