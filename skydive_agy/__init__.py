"""Windows desktop assistant inspired by Skydive, integrated with Antigravity CLI."""

from .config import AssistantConfig
from .models import ACTION_PLAN_JSON_SCHEMA, AssistantStep, DesktopAction, parse_assistant_step

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "ACTION_PLAN_JSON_SCHEMA",
    "AssistantConfig",
    "AssistantStep",
    "DesktopAction",
    "parse_assistant_step",
]
