"""Deterministic offline demo adapter for dry-run UI testing without API calls."""

from __future__ import annotations

from ..models import AssistantStep, DesktopAction
from ..screen import ScreenFrame
from .base import AdapterHealth, ModelAdapter


class ScriptedDemoAdapter(ModelAdapter):
    """Local scripted adapter used strictly for testing HUD, pointer overlay, and safety gates."""

    name = "demo"

    def health_check(self) -> AdapterHealth:
        return AdapterHealth(
            name=self.name,
            ready=True,
            authenticated=True,
            uses_existing_agy_quota=False,
            details="Deterministic offline demo adapter (no model call, no quota used).",
        )

    def plan_step(
        self,
        user_request: str,
        frame: ScreenFrame,
        history: list[str],
    ) -> AssistantStep:
        text = user_request.strip().lower()
        cx = frame.width // 2
        cy = frame.height // 2

        if "delete" in text or "remove" in text:
            return AssistantStep(
                spoken_response="This would delete an item, so please confirm first.",
                status_summary="Awaiting safety confirmation",
                actions=(
                    DesktopAction(
                        type="highlight",
                        box=(cx - 120, cy - 40, cx + 120, cy + 40),
                        label="Target requiring confirmation",
                    ),
                    DesktopAction(
                        type="press_keys",
                        keys=("delete",),
                        label="Delete selected item",
                        reason="Demo consequential action trigger.",
                        requires_confirmation=True,
                    ),
                ),
                done=True,
            )

        if "notepad" in text:
            return AssistantStep(
                spoken_response="Opening Notepad now.",
                status_summary="Launching Notepad",
                actions=(
                    DesktopAction(type="open_app", app_name="notepad", label="Open Notepad"),
                ),
                done=True,
            )

        if "highlight" in text or "point" in text:
            return AssistantStep(
                spoken_response="Pointing at the center of the screen.",
                status_summary="Highlighting target area",
                actions=(
                    DesktopAction(
                        type="highlight",
                        x=cx,
                        y=cy,
                        box=(cx - 140, cy - 60, cx + 140, cy + 60),
                        label="Demo visual pointer",
                    ),
                ),
                done=True,
            )

        return AssistantStep(
            spoken_response=f"Demo received: {user_request.strip()}",
            status_summary="Demo step complete",
            actions=(
                DesktopAction(
                    type="highlight",
                    x=cx,
                    y=cy,
                    label="Observed screen",
                ),
            ),
            done=True,
        )
