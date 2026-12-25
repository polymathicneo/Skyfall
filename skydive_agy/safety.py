"""Safety classification and execution control (pause/stop/mouse override)."""

from __future__ import annotations

import math
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

from .models import DesktopAction

HIGH_RISK_APPS = frozenset(
    {
        "powershell",
        "powershell.exe",
        "pwsh",
        "pwsh.exe",
        "cmd",
        "cmd.exe",
        "regedit",
        "regedit.exe",
        "diskpart",
        "diskpart.exe",
        "taskmgr",
        "taskmgr.exe",
        "control",
        "control.exe",
        "msiexec",
        "msiexec.exe",
        "shutdown",
        "shutdown.exe",
        "mmc",
        "mmc.exe",
        "wscript",
        "wscript.exe",
        "cscript",
        "cscript.exe",
        "mshta",
        "mshta.exe",
        "rundll32",
        "rundll32.exe",
        "wsl",
        "wsl.exe",
        "bash",
        "bash.exe",
        "python",
        "python.exe",
        "certutil",
        "certutil.exe",
        "bitsadmin",
        "bitsadmin.exe",
    }
)

HIGH_RISK_KEY_COMBOS = (
    frozenset({"alt", "f4"}),
    frozenset({"ctrl", "w"}),
    frozenset({"shift", "del"}),
    frozenset({"win", "r"}),
    frozenset({"ctrl", "shift", "esc"}),
    frozenset({"ctrl", "alt", "del"}),
)

KEY_ALIAS_MAP: dict[str, str] = {
    "control": "ctrl",
    "menu": "alt",
    "lwin": "win",
    "escape": "esc",
    "delete": "del",
}

HIGH_RISK_SCRIPT_EXTS = (".bat", ".cmd", ".ps1", ".vbs", ".js", ".jse", ".wsf", ".wsh", ".hta", ".lnk")

SINGLE_DESTRUCTIVE_KEYS = frozenset({"del"})

CONSEQUENTIAL_KEYWORD_RE = re.compile(
    r"\b("
    r"delet(?:e[sd]?|ing|ions?)|"
    r"remov(?:e[sd]?|ing|als?)|"
    r"eras(?:e[sd]?|ing|ures?)|"
    r"wip(?:e[sd]?|ing)|"
    r"destroy(?:s|ed|ing)?|"
    r"purg(?:e[sd]?|ing)|"
    r"empty(?:ing)?\s+(?:the\s+)?recycle\s+bin|"
    r"factory\s+reset|"
    r"format(?:s|ted|ting)?|"
    r"uninstall(?:s|ed|ing|ations?)?|"
    r"shut(?:s?\s+down|ting\s+down|-down|downs?)|"
    r"restart(?:s|ed|ing)?|"
    r"reboot(?:s|ed|ing)?|"
    r"purchas(?:e[sd]?|ing)|"
    r"buy(?:s|ing)?|bought|"
    r"pay(?:s|ing|ments?)?|paid|"
    r"checkouts?|"
    r"transfer(?:s|red|ring)?|"
    r"wir(?:e[sd]?|ing)|"
    r"send(?:s|ing)?|sent|"
    r"submit(?:s|ted|ting|tals?)?|submissions?|"
    r"publish(?:es|ed|ing)?|"
    r"deploy(?:s|ed|ing|ments?)?|"
    r"sign(?:s|ed|ing)?[\s\-]+out|signout|"
    r"log(?:s|ged|ging)?[\s\-]+out|logout|"
    r"passwords?|credentials?|tokens?|secrets?"
    r")\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class SafetyAssessment:
    """Result of evaluating whether an action needs explicit user confirmation."""

    requires_confirmation: bool
    risk_level: str  # "low", "medium", "high"
    reason: str


@dataclass(frozen=True)
class TargetValidation:
    """Result of validating image-relative action coordinates before actuation."""

    valid: bool
    reason: str = ""


_API_KEY_RE = re.compile(
    r"\b("
    r"AIza[0-9A-Za-z_\-]{20,}"
    r"|sk-[0-9A-Za-z_\-]{16,}"
    r"|ghp_[0-9A-Za-z]{20,}"
    r"|github_pat_[0-9A-Za-z_]{20,}"
    r"|xoxb-[0-9A-Za-z\-]{16,}"
    r"|AKIA[0-9A-Z]{16}"
    r"|eyJ[0-9A-Za-z_\-]+\.eyJ[0-9A-Za-z_\-]+\.[0-9A-Za-z_\-]+"
    r")\b"
)
_BEARER_RE = re.compile(r"(Bearer\s+)[0-9A-Za-z._\-+/=]{12,}", re.IGNORECASE)
_KV_SECRET_RE = re.compile(
    r"((?:password|passwd|secret|token|api[_\-]?key|authorization)\s*[:=]\s*)(\"[^\"]*\"|'[^']*'|\S+)",
    re.IGNORECASE,
)
_CTRL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]+")


def redact_sensitive_text(text: str) -> str:
    """Mask likely secrets/credentials in logs and history strings."""
    if not text:
        return text
    cleaned = _API_KEY_RE.sub("<REDACTED>", text)
    cleaned = _BEARER_RE.sub(r"\1<REDACTED>", cleaned)
    cleaned = _KV_SECRET_RE.sub(r"\1<REDACTED>", cleaned)
    return cleaned


def sanitize_untrusted_screen_text(text: str, max_len: int = 160) -> str:
    """Strip control chars, angle brackets (tag breakout defense), and clamp length."""
    cleaned = _CTRL_CHARS_RE.sub(" ", text).replace("<", " ").replace(">", " ").strip()
    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 3] + "..."
    return cleaned


def validate_action_target(action: DesktopAction, frame_width: int, frame_height: int) -> TargetValidation:
    """Ensure image-relative target coordinates fall cleanly inside the observed frame."""
    if frame_width <= 0 or frame_height <= 0:
        return TargetValidation(False, f"Invalid frame dimensions: {frame_width}x{frame_height}.")

    def _in_bounds(px: int, py: int, label: str) -> TargetValidation | None:
        if px < 0 or py < 0 or px >= frame_width or py >= frame_height:
            return TargetValidation(
                False,
                f"{label} ({px}, {py}) is outside observed frame {frame_width}x{frame_height}.",
            )
        return None

    if action.x is not None and action.y is not None:
        err = _in_bounds(action.x, action.y, "Target point")
        if err:
            return err
    if action.end_x is not None and action.end_y is not None:
        err = _in_bounds(action.end_x, action.end_y, "Drag end point")
        if err:
            return err
    if action.box is not None:
        x1, y1, x2, y2 = action.box
        if x1 > x2 or y1 > y2:
            return TargetValidation(False, f"Invalid box ordering: {action.box}.")
        if x1 < 0 or y1 < 0 or x2 > frame_width or y2 > frame_height:
            return TargetValidation(
                False,
                f"Box {action.box} extends outside observed frame {frame_width}x{frame_height}.",
            )
    return TargetValidation(True)


def validate_target_window(
    action: DesktopAction,
    captured_window: str,
    current_window: str,
) -> TargetValidation:
    """Reject actuation when the foreground window drifted or mismatches `target_window`."""
    cur = current_window.strip()
    cap = captured_window.strip()
    if action.target_window and cur:
        expected = action.target_window.strip()
        if expected.lower() not in cur.lower():
            return TargetValidation(
                False,
                f"Active window '{cur}' does not match expected target_window '{expected}'.",
            )
    if action.type in ("type_text", "press_keys") and not action.target_window and cap and cur:
        if cap != cur:
            return TargetValidation(
                False,
                f"Foreground window changed from '{cap}' to '{cur}' before keyboard input.",
            )
    return TargetValidation(True)


def assess_action(action: DesktopAction) -> SafetyAssessment:
    """Assess whether a desktop action is consequential and should require confirmation."""
    if action.type in ("highlight", "wait", "speak", "done"):
        return SafetyAssessment(False, "low", "Read-only or informational action.")

    if action.requires_confirmation:
        return SafetyAssessment(
            True,
            "high",
            action.reason or "The model marked this action as requiring confirmation.",
        )

    if action.type == "open_app" and action.app_name:
        cleaned_app = action.app_name.strip().strip('"').strip("'").lower()
        normalized = cleaned_app.replace("/", "\\").split("\\")[-1]
        if normalized in HIGH_RISK_APPS:
            return SafetyAssessment(
                True,
                "high",
                f"Opening system or shell tool '{action.app_name}' can make privileged changes.",
            )
        if normalized.endswith(HIGH_RISK_SCRIPT_EXTS):
            return SafetyAssessment(
                True,
                "high",
                f"Opening script/shortcut '{action.app_name}' can execute arbitrary commands.",
            )
        if "://" in cleaned_app and not cleaned_app.startswith(("http://", "https://")):
            return SafetyAssessment(
                True,
                "high",
                f"Opening non-HTTP URI scheme '{action.app_name}' requires confirmation.",
            )

    if action.type == "press_keys" and action.keys:
        combo = frozenset(
            KEY_ALIAS_MAP.get(k.lower().strip(), k.lower().strip()) for k in action.keys
        )
        if any(req.issubset(combo) for req in HIGH_RISK_KEY_COMBOS) or combo.issubset(SINGLE_DESTRUCTIVE_KEYS):
            combo_str = "+".join(action.keys)
            return SafetyAssessment(
                True,
                "high",
                f"Key combination '{combo_str}' can close windows, delete items, or open system tools.",
            )

    combined_text = " ".join(part for part in (action.text or "", action.label, action.reason) if part)
    match = CONSEQUENTIAL_KEYWORD_RE.search(combined_text)
    if match:
        return SafetyAssessment(
            True,
            "medium",
            f"Action mentions consequential operation '{match.group(0)}'.",
        )

    return SafetyAssessment(False, "low", "Standard desktop interaction.")


CONSEQUENTIAL_ACTION_TYPES = frozenset(
    {"click", "double_click", "right_click", "middle_click", "drag", "open_app", "press_keys"}
)


def gate_actions_with_confirmation(
    actions: list[DesktopAction],
    *,
    confirm_high_risk: bool = False,
    confirm_callback: Callable[[DesktopAction, SafetyAssessment], bool] | None = None,
    audit: Any | None = None,
) -> tuple[bool, dict[str, Any] | None]:
    """Pre-flight safety gate for an action batch.

    - Checks every action via `assess_action(action)`.
    - Triggers gate when `assessment.risk_level == "high"` OR `action.requires_confirmation`
      OR (`assessment.requires_confirmation` and `action.type in CONSEQUENTIAL_ACTION_TYPES`).
    - If `confirm_high_risk` is True, permits batch.
    - If `confirm_callback is None`, fails closed returning:
      `(False, {"ok": False, "blocked_high_risk": True, "reason": ..., "action_type": ..., "executed": []})`.
    - If `confirm_callback` is provided, invokes `confirm_callback(action, assessment)`.
      Returns `(False, {"ok": False, "blocked_high_risk": True, "denied_by_user": True, ...})` on False.
    """
    if confirm_high_risk:
        return True, None
    for action in actions:
        assessment = assess_action(action)
        should_gate = (
            assessment.risk_level == "high"
            or action.requires_confirmation
            or (assessment.requires_confirmation and action.type in CONSEQUENTIAL_ACTION_TYPES)
        )
        if not should_gate:
            continue
        if confirm_callback is None:
            if audit is not None:
                audit.record("blocked_high_risk", f"{action.type}: {assessment.reason}")
            return (
                False,
                {
                    "ok": False,
                    "blocked_high_risk": True,
                    "reason": assessment.reason,
                    "action_type": action.type,
                    "executed": [],
                },
            )
        if audit is not None:
            audit.record("confirm_prompt", f"{action.type}: {assessment.reason}")
        allowed = bool(confirm_callback(action, assessment))
        if audit is not None:
            audit.record("confirm_result", f"{action.type}: allowed={allowed}")
        if not allowed:
            return (
                False,
                {
                    "ok": False,
                    "blocked_high_risk": True,
                    "denied_by_user": True,
                    "reason": f"Denied by user: {assessment.reason}",
                    "action_type": action.type,
                    "executed": [],
                },
            )
    return True, None


class ExecutionControl:
    """Thread-safe pause/stop/override state shared by controller, input, and HUD."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._paused = False
        self._stopped = False
        self._override_reason: str | None = None
        self._revision = 0

    @property
    def revision(self) -> int:
        with self._lock:
            return self._revision

    def bump_revision(self) -> int:
        """Increment steering revision to cancel stale in-flight action batches."""
        with self._lock:
            self._revision += 1
            return self._revision

    @property
    def paused(self) -> bool:
        with self._lock:
            return self._paused

    @property
    def stopped(self) -> bool:
        with self._lock:
            return self._stopped

    @property
    def override_reason(self) -> str | None:
        with self._lock:
            return self._override_reason

    def pause(self, reason: str | None = None) -> None:
        with self._lock:
            self._paused = True
            if reason:
                self._override_reason = reason

    def resume(self) -> None:
        with self._lock:
            self._paused = False
            self._override_reason = None

    def stop(self, reason: str | None = None) -> None:
        with self._lock:
            self._stopped = True
            self._paused = False
            if reason:
                self._override_reason = reason

    def reset(self) -> None:
        with self._lock:
            self._paused = False
            self._stopped = False
            self._override_reason = None

    def wait_if_paused(self, poll_sec: float = 0.05) -> bool:
        """Block while paused; return False if stopped while waiting, True otherwise."""
        while True:
            with self._lock:
                if self._stopped:
                    return False
                if not self._paused:
                    return True
            time.sleep(poll_sec)

    def check_physical_mouse_override(
        self,
        expected_pos: tuple[int, int],
        actual_pos: tuple[int, int],
        threshold_px: int = 25,
    ) -> bool:
        """Return True and pause/mark override if the user physically moved the mouse."""
        dx = actual_pos[0] - expected_pos[0]
        dy = actual_pos[1] - expected_pos[1]
        if math.hypot(dx, dy) > threshold_px:
            self.stop("Physical mouse movement detected — handed control back to you.")
            return True
        return False
