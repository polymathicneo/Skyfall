"""Base interfaces for modular model adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from ..models import AssistantStep
from ..screen import ScreenFrame


@dataclass(frozen=True)
class AdapterHealth:
    """Health and authentication readiness reported by a model adapter."""

    name: str
    ready: bool
    authenticated: bool
    uses_existing_agy_quota: bool
    details: str
    action_required: str = ""


class ModelAdapter(ABC):
    """Modular interface converting a screen observation + user request into an AssistantStep."""

    name: str = "base"

    @abstractmethod
    def health_check(self) -> AdapterHealth:
        """Check binary/dependencies/sign-in readiness without extracting credentials."""

    @abstractmethod
    def plan_step(
        self,
        user_request: str,
        frame: ScreenFrame,
        history: list[str],
    ) -> AssistantStep:
        """Return the next structured step based on the current screenshot and history."""

    def reset_conversation(self) -> None:
        """Reset any multi-turn conversation state."""
        return None
