"""Configuration for the Skydive-inspired Antigravity desktop assistant."""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path


def discover_agy_executable() -> str | None:
    """Locate the documented Antigravity CLI executable (`agy` / `agy.exe`)."""
    on_path = shutil.which("agy") or shutil.which("agy.exe")
    if on_path:
        return on_path
    try:
        candidate = Path.home() / ".gemini" / "bin" / "agy.exe"
        if candidate.is_file():
            return str(candidate)
    except RuntimeError:
        return None
    return None


EXECUTION_PROFILES: dict[str, dict[str, object]] = {
    "balanced": {
        "label": "Balanced",
        "orchestrator_model": "gemini-4-carbon-medium",
        "executor_model": "gemini-helium-medium",
        "effort": None,
        "turbo": False,
        "action_delay_sec": 0.25,
        "cursor_glide_sec": 0.14,
    },
    "fastest": {
        "label": "Fastest (Helium)",
        "orchestrator_model": "gemini-helium-medium",
        "executor_model": "gemini-helium-medium",
        "effort": None,  # `agy.exe` rejects --effort with tier-suffixed model IDs like gemini-helium-medium.
        "turbo": True,
        "action_delay_sec": 0.03,
        "cursor_glide_sec": 0.04,
    },
    "neon-helium": {
        "label": "Neon+Helium",
        "orchestrator_model": "gemini-4-neon-medium",
        "executor_model": "gemini-helium-medium",
        "effort": None,
        "turbo": False,
        "action_delay_sec": 0.25,
        "cursor_glide_sec": 0.14,
    },
}

PROFILE_ORDER: tuple[str, ...] = ("balanced", "fastest", "neon-helium")


@dataclass
class AssistantConfig:
    """Runtime settings for desktop observation, model adapter, safety, and fallback voice."""

    project_root: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent)
    adapter: str = "agy"  # "agy", "gemini-live", "local-vlm", or "demo"
    transport: str = "print"  # "print" or "stream-json"
    profile: str = "balanced"
    agy_executable: str | None = field(default_factory=discover_agy_executable)
    model: str | None = None
    live_ws_model: str = "models/gemini-live-1"
    live_transport: str = "local"  # "local", "ws", or "webrtc"
    live_audio: bool = False
    live_fps: float = 1.0
    local_vlm_url: str = "http://127.0.0.1:11434/v1"
    local_vlm_model: str = "qwen3-vl:2b"
    local_vlm_api: str = "openai"  # "openai" (/v1/chat/completions) or "ollama" (/api/chat)
    orchestrator_model: str | None = "gemini-4-carbon-medium"
    executor_model: str | None = "gemini-helium-medium"
    effort: str | None = None
    dry_run: bool = False
    turbo: bool = False  # Faster actuation + auto-proceed low/medium; ALWAYS confirms high-risk.
    cursor_glide_sec: float = 0.14
    # Explicitly labeled as a Windows fallback (separate from native Antigravity voice mode).
    voice_backend: str = "windows-fallback"  # "windows-fallback" or "none"
    max_frames_kept: int = 5
    purge_frames_on_exit: bool = True
    redact_logs: bool = True
    frame_diff_threshold: float = 0.015
    max_steps_per_request: int = 12
    action_delay_sec: float = 0.25
    physical_mouse_override_px: int = 25
    capture_all_screens: bool = True
    agy_timeout_sec: int = 90
    speech_listen_timeout_sec: int = 8
    preferred_voice_hint: str = "Finn"  # Used only if installed; Windows default fallback otherwise.

    @property
    def runtime_dir(self) -> Path:
        return self.project_root / ".runtime"

    @property
    def frames_dir(self) -> Path:
        return self.runtime_dir / "frames"

    @property
    def schema_path(self) -> Path:
        return self.runtime_dir / "action_schema.json"

    def ensure_runtime_dirs(self) -> None:
        self.frames_dir.mkdir(parents=True, exist_ok=True)

    def apply_profile(self, profile_name: str) -> str:
        """Apply an explicit user-selected execution profile (no silent model switching)."""
        key = profile_name.strip().lower()
        if key not in EXECUTION_PROFILES:
            raise ValueError(f"Unknown profile {profile_name!r}; expected one of {tuple(EXECUTION_PROFILES)}")
        spec = EXECUTION_PROFILES[key]
        self.profile = key
        self.model = None
        self.orchestrator_model = str(spec["orchestrator_model"])
        self.executor_model = str(spec["executor_model"])
        self.effort = spec.get("effort")  # type: ignore[assignment]
        self.turbo = bool(spec["turbo"])
        self.action_delay_sec = float(spec["action_delay_sec"])  # type: ignore[arg-type]
        self.cursor_glide_sec = float(spec["cursor_glide_sec"])  # type: ignore[arg-type]
        return str(spec["label"])
