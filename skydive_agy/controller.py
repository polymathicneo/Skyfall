"""Core orchestration loop: Observe -> Plan -> Safety Gate -> Highlight -> Act -> Verify."""

from __future__ import annotations

import threading
import time
from typing import Callable

from .adapters.base import ModelAdapter
from .audit import RedactedAuditLog
from .config import AssistantConfig
from .input_win32 import Win32InputController, is_escape_pressed
from .models import DesktopAction
from .safety import (
    ExecutionControl,
    assess_action,
    redact_sensitive_text,
    validate_action_target,
    validate_target_window,
)
from .screen import ScreenFrame, ScreenObserver, get_active_window_title, image_point_to_screen
from .voice import VoiceEngine


class DesktopAssistantController:
    """Coordinates screen observation, model adapter planning, safety, voice fallback, and UI."""

    def __init__(
        self,
        config: AssistantConfig,
        adapter: ModelAdapter,
        observer: ScreenObserver,
        actuator: Win32InputController,
        voice: VoiceEngine,
        control: ExecutionControl | None = None,
        on_notice: Callable[[str, bool], None] | None = None,
        on_pointer: Callable[[int, int, str], None] | None = None,
        on_box: Callable[[tuple[int, int, int, int], str, bool], None] | None = None,
        on_clear_overlay: Callable[[], None] | None = None,
        confirm_fn: Callable[[str, str], bool] | None = None,
        on_paused: Callable[[bool], None] | None = None,
        on_listening: Callable[[bool], None] | None = None,
        active_window_fn: Callable[[], str] | None = None,
        on_paused_cursor: Callable[[int, int, str], None] | None = None,
        audit_log: RedactedAuditLog | None = None,
    ) -> None:
        self.config = config
        self.adapter = adapter
        self.observer = observer
        self.actuator = actuator
        self.voice = voice
        self.control = control or ExecutionControl()
        self._on_notice = on_notice or (lambda _m, _r: None)
        self._on_pointer = on_pointer or (lambda _x, _y, _l: None)
        self._on_box = on_box or (lambda _b, _l, _r: None)
        self._on_clear_overlay = on_clear_overlay or (lambda: None)
        self._confirm_fn = confirm_fn or (lambda _s, _r: False)
        self._on_paused = on_paused or (lambda _p: None)
        self._on_listening = on_listening or (lambda _l: None)
        self._active_window_fn = active_window_fn
        self._on_paused_cursor = on_paused_cursor or (lambda _x, _y, _l: None)
        self.audit_log = audit_log or RedactedAuditLog()

        self._active_thread: threading.Thread | None = None
        self._esc_thread_stop = threading.Event()
        self._last_agent_cursor_pos: tuple[int, int] | None = None
        self.last_history: list[str] = []

    def stop(self, reason: str = "Stopped.") -> None:
        self.control.stop(reason)
        self.voice.stop_speaking()
        self._on_clear_overlay()
        self._on_paused(False)
        self._on_notice(reason, False)

    def toggle_pause(self) -> None:
        if self.control.paused:
            self.control.resume()
            self._on_paused(False)
            self._on_notice("Resumed.", False)
        else:
            self.control.pause("Paused by user.")
            self.voice.stop_speaking()
            self._on_paused(True)
            self._on_notice("Paused. Click Resume to continue.", False)

    def start_request_async(self, user_request: str) -> None:
        if self._active_thread and self._active_thread.is_alive():
            self._on_notice("Busy with current task. Press Stop (Esc) first.", True)
            return
        self._active_thread = threading.Thread(
            target=self.run_request, args=(user_request,), daemon=True
        )
        self._active_thread.start()

    def trigger_voice_command_async(self) -> None:
        def _worker() -> None:
            self._on_listening(True)
            self._on_notice("Listening via Windows Speech Fallback (not native Antigravity voice)...", False)
            try:
                transcript = self.voice.listen_once(timeout_sec=self.config.speech_listen_timeout_sec)
            finally:
                self._on_listening(False)
            if not transcript:
                self._on_notice("No speech captured (check mic or Windows Speech Recognizer).", True)
                return
            self._on_notice(f"Heard (Win Fallback): {transcript}", False)
            self.run_request(transcript)

        threading.Thread(target=_worker, daemon=True).start()

    def _start_esc_watcher(self) -> None:
        self._esc_thread_stop.clear()

        def _watch() -> None:
            while not self._esc_thread_stop.is_set() and not self.control.stopped:
                if is_escape_pressed():
                    self.stop("Stopped by Escape key.")
                    return
                time.sleep(0.05)

        threading.Thread(target=_watch, daemon=True).start()

    def _log_notice(self, message: str, risk: bool) -> None:
        text = redact_sensitive_text(message) if self.config.redact_logs else message
        self.audit_log.record("risk_notice" if risk else "notice", text)
        self._on_notice(text, risk)

    def _record_history(self, entry: str) -> None:
        text = redact_sensitive_text(entry) if self.config.redact_logs else entry
        self.audit_log.record("history", text)
        self.last_history.append(text)

    def _current_active_window(self) -> str:
        if self._active_window_fn is not None:
            return self._active_window_fn()
        if not self.actuator.dry_run:
            return get_active_window_title()
        return ""

    def _check_inter_action_mouse_override(self) -> bool:
        if self._last_agent_cursor_pos is None:
            return False
        actual = self.actuator.get_cursor_pos()
        if self.control.check_physical_mouse_override(
            self._last_agent_cursor_pos,
            actual,
            threshold_px=self.config.physical_mouse_override_px,
        ):
            reason = self.control.override_reason or "Physical mouse movement detected."
            self.audit_log.record("override", reason)
            self._on_paused_cursor(actual[0], actual[1], "Mouse override")
            self._log_notice(reason, True)
            return True
        return False

    def _execute_action(
        self,
        action: DesktopAction,
        frame_width: int | None = None,
        frame_height: int | None = None,
        origin_x: int = 0,
        origin_y: int = 0,
        captured_window: str = "",
    ) -> tuple[bool, str]:
        if frame_width is not None and frame_height is not None:
            validation = validate_action_target(action, frame_width, frame_height)
            if not validation.valid:
                return False, f"Rejected invalid target: {validation.reason}"

        if action.type in (
            "move",
            "click",
            "double_click",
            "right_click",
            "middle_click",
            "drag",
            "scroll",
            "type_text",
            "press_keys",
        ):
            win_check = validate_target_window(action, captured_window, self._current_active_window())
            if not win_check.valid:
                return False, f"Rejected window mismatch: {win_check.reason}"

        assessment = assess_action(action)

        # Translate image-relative coordinates to virtual desktop coordinates.
        sx = sy = ex = ey = None
        if action.x is not None and action.y is not None:
            sx, sy = image_point_to_screen(action.x, action.y, origin_x, origin_y)
        if action.end_x is not None and action.end_y is not None:
            ex, ey = image_point_to_screen(action.end_x, action.end_y, origin_x, origin_y)
        sbox: tuple[int, int, int, int] | None = None
        if action.box is not None:
            x1, y1 = image_point_to_screen(action.box[0], action.box[1], origin_x, origin_y)
            x2, y2 = image_point_to_screen(action.box[2], action.box[3], origin_x, origin_y)
            sbox = (x1, y1, x2, y2)

        # Show visual pointer / highlight before acting
        if sbox is not None:
            self._on_box(sbox, action.label or action.type, assessment.requires_confirmation)
        elif sx is not None and sy is not None:
            self._on_pointer(sx, sy, action.label or action.type)

        if assessment.requires_confirmation:
            summary = action.label or f"{action.type}"
            if self.config.turbo and assessment.risk_level != "high":
                self.audit_log.record(
                    "turbo_auto_proceed",
                    f"{summary} (risk={assessment.risk_level}): {assessment.reason}",
                )
            else:
                self.audit_log.record("confirm_prompt", f"{summary}: {assessment.reason}")
                allowed = self._confirm_fn(summary, assessment.reason)
                self.audit_log.record("confirm_result", f"{summary}: allowed={allowed}")
                if not allowed:
                    return False, f"Denied by user: {summary} ({assessment.reason})"

        if not self.control.wait_if_paused():
            return False, "Stopped before execution."

        if self._check_inter_action_mouse_override():
            return False, self.control.override_reason or "Physical mouse override detected."

        if action.type == "move":
            assert sx is not None and sy is not None
            self._last_agent_cursor_pos = self.actuator.move_cursor(sx, sy)
        elif action.type == "click":
            assert sx is not None and sy is not None
            self.actuator.click(sx, sy)
            self._last_agent_cursor_pos = (sx, sy)
        elif action.type == "double_click":
            assert sx is not None and sy is not None
            self.actuator.double_click(sx, sy)
            self._last_agent_cursor_pos = (sx, sy)
        elif action.type == "right_click":
            assert sx is not None and sy is not None
            self.actuator.right_click(sx, sy)
            self._last_agent_cursor_pos = (sx, sy)
        elif action.type == "middle_click":
            assert sx is not None and sy is not None
            self.actuator.middle_click(sx, sy)
            self._last_agent_cursor_pos = (sx, sy)
        elif action.type == "drag":
            assert all(v is not None for v in (sx, sy, ex, ey))
            self.actuator.drag(sx, sy, ex, ey)  # type: ignore[arg-type]
            self._last_agent_cursor_pos = (ex, ey)
        elif action.type == "scroll":
            assert action.scroll_delta is not None
            self.actuator.scroll(action.scroll_delta, sx, sy)
            if sx is not None and sy is not None:
                self._last_agent_cursor_pos = (sx, sy)
        elif action.type == "type_text":
            assert action.text is not None
            self.actuator.type_text(action.text)
        elif action.type == "press_keys":
            self.actuator.press_keys(action.keys)
        elif action.type == "open_app":
            assert action.app_name is not None
            self.actuator.open_app(action.app_name)
        elif action.type == "highlight":
            pass
        elif action.type == "wait":
            ms = max(0, min(action.duration_ms or 500, 10000))
            time.sleep(ms / 1000.0)
        elif action.type == "speak":
            if action.text:
                self.voice.speak_async(action.text)
        elif action.type == "done":
            pass

        return True, f"Executed {action.type}" + (f" ({action.label})" if action.label else "")

    def run_request(
        self,
        user_request: str,
        initial_frame: ScreenFrame | None = None,
        expected_revision: int | None = None,
    ) -> list[str]:
        """Run the bounded observe-plan-act-verify loop synchronously and return history."""
        self.control.reset()
        self.adapter.reset_conversation()
        self.last_history = []
        self._last_agent_cursor_pos = None
        self.audit_log.record("request", user_request)
        self._start_esc_watcher()

        def _is_stale() -> bool:
            return expected_revision is not None and self.control.revision != expected_revision

        try:
            for step_idx in range(1, self.config.max_steps_per_request + 1):
                if not self.control.wait_if_paused():
                    break
                if _is_stale():
                    msg = "Cancelled stale task due to newer user steering revision."
                    self._record_history(msg)
                    self._log_notice(msg, False)
                    break
                if step_idx > 1 and self._check_inter_action_mouse_override():
                    break

                if step_idx == 1 and initial_frame is not None and initial_frame.path.is_file():
                    frame = initial_frame
                else:
                    frame = self.observer.capture()
                self._log_notice(f"Step {step_idx}: Planning ({self.adapter.name})...", False)
                try:
                    try:
                        step = self.adapter.plan_step(user_request, frame, self.last_history, step_index=step_idx)  # type: ignore[call-arg]
                    except TypeError:
                        step = self.adapter.plan_step(user_request, frame, self.last_history)
                except Exception as exc:
                    msg = f"Adapter error: {exc}"
                    self._record_history(msg)
                    self._log_notice(msg, True)
                    break

                if step.spoken_response:
                    self._log_notice(step.spoken_response, False)
                    self.voice.speak_async(step.spoken_response)

                expected_window = frame.active_window_title
                for action in step.actions:
                    if not self.control.wait_if_paused():
                        break
                    if _is_stale():
                        msg = "Cancelled stale action batch due to newer user steering revision."
                        self._record_history(msg)
                        self._log_notice(msg, False)
                        return self.last_history
                    try:
                        ok, note = self._execute_action(
                            action,
                            frame_width=frame.width,
                            frame_height=frame.height,
                            origin_x=frame.origin_x,
                            origin_y=frame.origin_y,
                            captured_window=expected_window,
                        )
                    except InterruptedError as exc:
                        self._record_history(str(exc))
                        self._log_notice(str(exc), True)
                        return self.last_history

                    self._record_history(note)
                    if not ok:
                        self._log_notice(note, True)
                        return self.last_history

                    if action.type == "open_app" and not self.actuator.dry_run:
                        time.sleep(0.9)
                    if action.type in ("open_app", "click", "double_click", "right_click", "middle_click"):
                        refreshed = self._current_active_window()
                        if refreshed:
                            expected_window = refreshed

                    if self.config.action_delay_sec > 0 and not self.actuator.dry_run:
                        time.sleep(self.config.action_delay_sec)

                if step.done:
                    break
        finally:
            self._esc_thread_stop.set()
            if self.config.purge_frames_on_exit:
                self.observer.cleanup()

        return self.last_history
