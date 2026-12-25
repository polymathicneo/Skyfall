"""Continuous background frame watcher and Live Dictate (speak-while-typing) router.

NOTE:
Continuous voice capture in this module is driven by whatever `VoiceEngine` is provided
(on Windows without a Gemini Live API key, that is `WindowsSpeechFallbackEngine` —
explicitly separate from native Antigravity Voice Mode).
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Callable

from .audit import RedactedAuditLog
from .input_win32 import Win32InputController
from .safety import ExecutionControl, redact_sensitive_text
from .screen import ScreenFrame, ScreenObserver

STOP_PHRASES = frozenset({"stop dictating", "stop listening", "stop typing", "stop"})
NEWLINE_PHRASES = frozenset({"new line", "newline", "press enter"})
BACKSPACE_PHRASES = frozenset({"backspace", "delete last"})


class LiveFrameWatcher:
    """Continuously samples and diffs desktop frames in the background (auto-purged on stop)."""

    def __init__(
        self,
        observer: ScreenObserver,
        fps: float = 1.5,
        min_diff_ratio: float = 0.01,
        on_frame: Callable[[ScreenFrame], None] | None = None,
    ) -> None:
        self.observer = observer
        self.interval_sec = 1.0 / max(0.2, float(fps))
        self.min_diff_ratio = max(0.0, float(min_diff_ratio))
        self._on_frame = on_frame
        self._stop_evt = threading.Event()
        self._paused = threading.Event()
        self._thread: threading.Thread | None = None
        self._latest_frame: ScreenFrame | None = None
        self._lock = threading.Lock()

    @property
    def latest_frame(self) -> ScreenFrame | None:
        with self._lock:
            return self._latest_frame

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def pause(self) -> None:
        self._paused.set()

    def resume(self) -> None:
        self._paused.clear()

    def start(self) -> None:
        if self.is_running:
            return
        self._stop_evt.clear()
        self._paused.clear()

        def _loop() -> None:
            while not self._stop_evt.is_set():
                if self._paused.is_set():
                    time.sleep(0.05)
                    continue
                t0 = time.perf_counter()
                try:
                    frame = self.observer.capture()
                except Exception:
                    time.sleep(self.interval_sec)
                    continue
                with self._lock:
                    self._latest_frame = frame
                if frame.changed_ratio >= self.min_diff_ratio and self._on_frame is not None:
                    self._on_frame(frame)
                elapsed = time.perf_counter() - t0
                sleep_for = max(0.02, self.interval_sec - elapsed)
                self._stop_evt.wait(sleep_for)

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()

    def stop(self, purge_frames: bool = True) -> None:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if purge_frames:
            self.observer.cleanup()


class LiveDictationRouter:
    """Routes continuous recognized speech immediately into active-window typing."""

    def __init__(
        self,
        actuator: Win32InputController,
        control: ExecutionControl | None = None,
        on_notice: Callable[[str, bool], None] | None = None,
        on_stop_requested: Callable[[], None] | None = None,
        audit_log: RedactedAuditLog | None = None,
    ) -> None:
        self.actuator = actuator
        self.control = control or ExecutionControl()
        self._on_notice = on_notice or (lambda _m, _r: None)
        self._on_stop_requested = on_stop_requested or (lambda: None)
        self.audit_log = audit_log or RedactedAuditLog()
        self.active = False

    def handle_transcript(self, raw_text: str) -> str:
        """Process one live spoken chunk; returns action summary ('typed', 'command', 'stopped', 'ignored')."""
        text = raw_text.strip()
        if not text:
            return "ignored"
        if self.control.stopped or self.control.paused:
            return "ignored"

        lower = text.lower().rstrip(".!?")
        if lower in STOP_PHRASES:
            self.active = False
            self.audit_log.record("live_dictate", "stopped by voice command")
            self._on_notice("Live Dictate stopped by voice.", False)
            self._on_stop_requested()
            return "stopped"

        if lower in NEWLINE_PHRASES:
            self.actuator.press_keys(["enter"])
            self.audit_log.record("live_dictate", "command=enter")
            self._on_notice("Live Dictate: [Enter]", False)
            return "command"

        if lower in BACKSPACE_PHRASES:
            self.actuator.press_keys(["backspace"])
            self.audit_log.record("live_dictate", "command=backspace")
            self._on_notice("Live Dictate: [Backspace]", False)
            return "command"

        chunk = text + " "
        self.actuator.type_text(chunk)
        safe = redact_sensitive_text(text)
        self.audit_log.record("live_dictate", f"typed={safe!r}")
        self._on_notice(f"Live Dictate (Win Fallback): {safe}", False)
        return "typed"
