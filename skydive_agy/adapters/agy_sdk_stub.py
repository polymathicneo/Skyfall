"""Stub adapter documenting why the Antigravity Python SDK is not used by default."""

from __future__ import annotations

from ..models import AssistantStep
from ..screen import ScreenFrame
from .base import AdapterHealth, ModelAdapter


class AntigravitySdkAdapter(ModelAdapter):
    """Honest placeholder for `google-antigravity` Python SDK (NOT active by default).

    The public `google-antigravity` Python SDK is not installed in this environment and its
    documented authentication paths require `GEMINI_API_KEY` or Google Cloud / Vertex AI
    ADC credentials — it does NOT reuse the consumer Antigravity App OAuth account quota.
    """

    name = "agy-sdk-stub"

    def health_check(self) -> AdapterHealth:
        return AdapterHealth(
            name=self.name,
            ready=False,
            authenticated=False,
            uses_existing_agy_quota=False,
            details=(
                "`google-antigravity` SDK is not installed and requires `GEMINI_API_KEY` or "
                "Vertex AI/ADC credentials rather than your existing Antigravity App quota."
            ),
            action_required=(
                "Use `--adapter agy` (supported `agy.exe` CLI) to reuse your existing "
                "Antigravity account quota without creating a new API key."
            ),
        )

    def plan_step(
        self,
        user_request: str,
        frame: ScreenFrame,
        history: list[str],
    ) -> AssistantStep:
        raise RuntimeError(
            "AntigravitySdkAdapter is a documented stub only. The Python SDK requires a "
            "separate GEMINI_API_KEY or Vertex AI/ADC setup and is disabled to honor the "
            "no-new-API-key constraint."
        )
