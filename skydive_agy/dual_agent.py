"""Modular two-agent real-time desktop pipeline (`ObserverAgent` + `ExecutorAgent`).

Architecture:
- Agent 1 (`ObserverAgent`): Continuously watches/diffs screen frames in the background
  via `LiveFrameWatcher`, listens for continuous voice commands (explicitly via the
  active `VoiceEngine` — `WindowsSpeechFallbackEngine` is NOT native Antigravity voice),
  intercepts instant barge-in control words (`stop`, `cancel`, `halt`, `pause`, `resume`),
  routes `quick type <text>` directly with zero LLM latency, and keeps the newest
  `TaskDirective` hot with a pre-captured `ScreenFrame`.
- Agent 2 (`ExecutorAgent`): Dedicated computer-use worker thread that optionally pre-warms
  `AgyStreamCliAdapter` (`agy.exe --input-format stream-json`), pauses background watching
  during actuation to avoid flicker, executes direct or planned actions through
  `DesktopAssistantController` (preserving safety confirmations, target/window validation,
  log redaction, `Esc` abort, physical mouse override, and `PointerOverlay`), and records
  latency per task.
"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from typing import Callable

from .audit import RedactedAuditLog
from .controller import DesktopAssistantController
from .live_session import LiveFrameWatcher
from .models import DesktopAction
from .safety import redact_sensitive_text
from .screen import ScreenFrame

_BARGE_IN_STOP = frozenset(
    {
        "stop",
        "cancel",
        "halt",
        "stop now",
        "abort",
        "roka",
        "roknus",
        "banda gara",
        "band gara",
        "cancel gara",
        "रोक",
        "रोक्नुस्",
        "बन्द गर",
    }
)
_BARGE_IN_PAUSE = frozenset(
    {
        "pause",
        "hold on",
        "wait a second",
        "parkha",
        "ekchin roka",
        "पर्ख",
        "एकछिन रोक",
    }
)
_BARGE_IN_RESUME = frozenset(
    {
        "resume",
        "continue",
        "agadi badha",
        "chalau",
        "अगाडि बढ",
        "चलाउ",
    }
)
_CONFIRM_ALLOW = frozenset(
    {
        "allow",
        "allow gara",
        "hunchha",
        "huncha",
        "yes",
        "thik chha",
        "thik cha",
        "हुन्छ",
        "ठीक छ",
    }
)
_CONFIRM_DENY = frozenset(
    {
        "deny",
        "deny gara",
        "nagara",
        "cancel gara",
        "no",
        "नगर",
    }
)
_QUICK_TYPE_PREFIX = "quick type "
_TYPE_PREFIXES = ("quick type ", "type gara ", "type ", "write ", "likha ", "lekha ", "लेख ")
_INSTANT_OPEN_APPS = {
    "notepad": "notepad",
    "calculator": "calculator",
    "calc": "calculator",
    "paint": "paint",
    "chrome": "chrome",
    "edge": "edge",
    "explorer": "explorer",
    "file explorer": "explorer",
    "word": "new word",
    "new word": "new word",
    "क्याल्कुलेटर": "calculator",
    "नोटप्याड": "notepad",
    "वर्ड": "new word",
    "पेन्ट": "paint",
    "क्रोम": "chrome",
    "एज": "edge",
    "एक्सप्लोरर": "explorer",
    "फाइल एक्सप्लोरर": "explorer",
}
_INSTANT_SCROLL_DOWN = frozenset(
    {"scroll down", "tala scroll gara", "tala gara", "scroll tala", "तल स्क्रोल गर", "तल गर"}
)
_INSTANT_SCROLL_UP = frozenset(
    {"scroll up", "mathi scroll gara", "mathi gara", "scroll mathi", "माथि स्क्रोल गर", "माथि गर"}
)
_INSTANT_SHORTCUTS: dict[str, tuple[str, ...]] = {
    "new line": ("enter",),
    "newline": ("enter",),
    "press enter": ("enter",),
    "naya line": ("enter",),
    "नयाँ लाइन": ("enter",),
    "undo": ("ctrl", "z"),
    "undo gara": ("ctrl", "z"),
    "copy": ("ctrl", "c"),
    "copy gara": ("ctrl", "c"),
    "paste": ("ctrl", "v"),
    "paste gara": ("ctrl", "v"),
    "select all": ("ctrl", "a"),
    "sabai select gara": ("ctrl", "a"),
    "new document": ("ctrl", "n"),
    "new tab": ("ctrl", "n"),
}


def parse_barge_in_command(raw_text: str) -> str | None:
    """Classify a voice/text barge-in control command ('stop', 'pause', 'resume') or None."""
    cleaned = raw_text.strip().lower().rstrip(".!?।")
    if not cleaned:
        return None
    if cleaned in _BARGE_IN_STOP:
        return "stop"
    if cleaned in _BARGE_IN_PAUSE:
        return "pause"
    if cleaned in _BARGE_IN_RESUME:
        return "resume"
    return None


def parse_confirmation_reply(raw_text: str) -> bool | None:
    """Parse a spoken/typed confirmation reply into True (allow), False (deny), or None."""
    cleaned = raw_text.strip().lower().rstrip(".!?।")
    if not cleaned:
        return None
    if cleaned in _CONFIRM_ALLOW:
        return True
    if cleaned in _CONFIRM_DENY:
        return False
    return None


def parse_instant_command(raw_text: str) -> DesktopAction | None:
    """Match direct commands that execute in <50ms with zero LLM thought-process latency."""
    text = raw_text.strip()
    if not text:
        return None
    lower = text.lower()
    lower_clean = lower.rstrip(".!?।")

    for prefix in _TYPE_PREFIXES:
        if lower.startswith(prefix):
            payload = text[len(prefix):]
            if payload:
                return DesktopAction(type="type_text", text=payload, label="Instant type")

    app_key: str | None = None
    if lower_clean.startswith("open "):
        app_key = lower_clean[5:].strip()
    elif lower_clean.startswith("khola "):
        app_key = lower_clean[6:].strip()
    elif lower_clean.endswith(" khola"):
        app_key = lower_clean[:-6].strip()
    elif lower_clean.startswith("खोल "):
        app_key = lower_clean[4:].strip()
    elif lower_clean.endswith(" खोल"):
        app_key = lower_clean[:-4].strip()

    if app_key is not None and app_key in _INSTANT_OPEN_APPS:
        return DesktopAction(
            type="open_app",
            app_name=_INSTANT_OPEN_APPS[app_key],
            label=f"Open {app_key}",
        )

    if lower_clean in _INSTANT_SCROLL_DOWN:
        return DesktopAction(type="scroll", scroll_delta=-360, label="Scroll down")
    if lower_clean in _INSTANT_SCROLL_UP:
        return DesktopAction(type="scroll", scroll_delta=360, label="Scroll up")

    if lower_clean in _INSTANT_SHORTCUTS:
        keys = _INSTANT_SHORTCUTS[lower_clean]
        return DesktopAction(type="press_keys", keys=keys, label=lower_clean.title())

    return None


@dataclass(frozen=True)
class TaskDirective:
    """Queued user request paired with the freshest pre-captured ScreenFrame."""

    request: str
    frame: ScreenFrame | None
    created_at: float
    revision: int = 0
    interrupt_current: bool = True


@dataclass(frozen=True)
class DirectActionDirective:
    """Zero-LLM direct action dispatched straight to ExecutorAgent."""

    action: DesktopAction
    created_at: float
    revision: int = 0
    label: str = ""


@dataclass(frozen=True)
class DualAgentStatus:
    """Live telemetry snapshot of the two-agent streaming runtime."""

    running: bool
    observer_fps: float
    voice_listening: bool
    adapter_warm: bool
    queue_depth: int
    completed_tasks: int
    last_latency_sec: float | None


def _drain_queue(q: queue.Queue[TaskDirective | DirectActionDirective]) -> int:
    drained = 0
    while True:
        try:
            q.get_nowait()
            q.task_done()
            drained += 1
        except queue.Empty:
            return drained


class ObserverAgent:
    """Agent 1: Continuous screen frame watcher + barge-in voice/text router."""

    def __init__(
        self,
        controller: DesktopAssistantController,
        directive_queue: queue.Queue[TaskDirective | DirectActionDirective],
        fps: float = 1.5,
        min_diff_ratio: float = 0.01,
        on_notice: Callable[[str, bool], None] | None = None,
        audit_log: RedactedAuditLog | None = None,
    ) -> None:
        self.controller = controller
        self.directive_queue = directive_queue
        self.fps = max(0.2, float(fps))
        self.watcher = LiveFrameWatcher(
            observer=controller.observer,
            fps=self.fps,
            min_diff_ratio=min_diff_ratio,
        )
        self._on_notice = on_notice or controller._on_notice
        self.audit_log = audit_log or controller.audit_log
        self.voice_listening = False

    @property
    def latest_frame(self) -> ScreenFrame | None:
        return self.watcher.latest_frame

    def start(self, enable_voice_stream: bool = True) -> None:
        self.watcher.start()
        if enable_voice_stream:
            started = self.controller.voice.start_continuous_listen(
                on_transcript=self.handle_spoken_text,
                on_error=lambda err: self._on_notice(
                    f"Voice stream error ({self.controller.voice.display_label}): {redact_sensitive_text(err)}",
                    True,
                ),
            )
            self.voice_listening = bool(started)

    def pause_watcher(self) -> None:
        self.watcher.pause()

    def resume_watcher(self) -> None:
        self.watcher.resume()

    def stop(self, purge_frames: bool = True) -> None:
        if self.voice_listening:
            self.controller.voice.stop_continuous_listen()
            self.voice_listening = False
        self.watcher.stop(purge_frames=purge_frames)

    def _enqueue_replacing_stale(self, directive: TaskDirective | DirectActionDirective) -> None:
        _drain_queue(self.directive_queue)
        self.directive_queue.put(directive)

    def handle_spoken_text(self, raw_text: str) -> str:
        """Classify a live spoken transcript into barge-in control, quick-type, or queued task."""
        text = raw_text.strip()
        if not text:
            return "ignored"
        barge_in = parse_barge_in_command(text)

        if barge_in == "stop":
            self.controller.control.bump_revision()
            drained = _drain_queue(self.directive_queue)
            self.controller.stop("Stopped by voice barge-in.")
            self.audit_log.record("observer_barge_in", f"stop (drained={drained})")
            return "stopped"

        if barge_in == "pause":
            self.controller.control.pause("Paused by voice.")
            self.controller.voice.stop_speaking()
            self.controller._on_paused(True)
            self._on_notice("Paused by voice. Say 'resume' to continue.", False)
            self.audit_log.record("observer_barge_in", "pause")
            return "paused"

        if barge_in == "resume":
            self.controller.control.resume()
            self.controller._on_paused(False)
            self._on_notice("Resumed by voice.", False)
            self.audit_log.record("observer_barge_in", "resume")
            return "resumed"

        return self.submit_text(text, source="voice")

    def submit_text(self, raw_text: str, source: str = "text") -> str:
        """Submit a command via Instant Reflex Router (<50ms) or queued LLM task."""
        text = raw_text.strip()
        if not text:
            return "ignored"

        instant = parse_instant_command(text)
        rev = self.controller.control.bump_revision()
        if instant is not None:
            self._enqueue_replacing_stale(
                DirectActionDirective(action=instant, created_at=time.time(), revision=rev, label=instant.label)
            )
            self.audit_log.record(
                "observer_direct",
                f"rev={rev} source={source} type={instant.type} detail={redact_sensitive_text(instant.text or instant.app_name or instant.label)!r}",
            )
            return "direct_action"

        frame = self.latest_frame
        self._enqueue_replacing_stale(
            TaskDirective(request=text, frame=frame, created_at=time.time(), revision=rev, interrupt_current=True)
        )
        self.audit_log.record(
            "observer_task",
            f"rev={rev} source={source} has_frame={frame is not None} request={redact_sensitive_text(text)!r}",
        )
        return "queued_task"


class ExecutorAgent:
    """Agent 2: Dedicated computer-use worker consuming directives from ObserverAgent."""

    def __init__(
        self,
        controller: DesktopAssistantController,
        directive_queue: queue.Queue[TaskDirective | DirectActionDirective],
        observer_agent: ObserverAgent,
        audit_log: RedactedAuditLog | None = None,
    ) -> None:
        self.controller = controller
        self.directive_queue = directive_queue
        self.observer_agent = observer_agent
        self.audit_log = audit_log or controller.audit_log
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self.completed_tasks = 0
        self.last_latency_sec: float | None = None

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def adapter_warm(self) -> bool:
        return bool(getattr(self.controller.adapter, "is_running", False))

    def prewarm(self) -> bool:
        """Optionally start a persistent streaming CLI adapter before the first command arrives."""
        start_fn = getattr(self.controller.adapter, "start", None)
        if not callable(start_fn):
            return False
        try:
            start_fn(frames_dir=self.controller.config.frames_dir)
            self.audit_log.record("executor_prewarm", f"warmed {self.controller.adapter.name}")
            return True
        except Exception as exc:
            msg = f"Pre-warm skipped ({self.controller.adapter.name}): {redact_sensitive_text(str(exc))}"
            self.audit_log.record("executor_prewarm_error", msg)
            self.controller._log_notice(msg, True)
            return False

    def start(self, prewarm_adapter: bool = True) -> None:
        if self.is_running:
            return
        self._stop_evt.clear()
        if prewarm_adapter:
            self.prewarm()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        self.controller.control.stop("Dual-agent executor stopped.")
        _drain_queue(self.directive_queue)
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None

    def _run_direct(self, directive: DirectActionDirective) -> None:
        self.controller.control.reset()
        self.observer_agent.pause_watcher()
        t0 = time.perf_counter()
        try:
            frame = self.observer_agent.latest_frame
            ok, note = self.controller._execute_action(
                directive.action,
                frame_width=frame.width if frame else None,
                frame_height=frame.height if frame else None,
                origin_x=frame.origin_x if frame else 0,
                origin_y=frame.origin_y if frame else 0,
                captured_window=frame.active_window_title if frame else "",
            )
            self.controller._record_history(note)
            self.controller._log_notice(note, not ok)
        finally:
            elapsed = time.perf_counter() - t0
            with self._lock:
                self.completed_tasks += 1
                self.last_latency_sec = elapsed
            self.observer_agent.resume_watcher()

    def _run_task(self, directive: TaskDirective) -> None:
        self.observer_agent.pause_watcher()
        t0 = time.perf_counter()
        try:
            self.controller.run_request(
                directive.request,
                initial_frame=directive.frame,
                expected_revision=directive.revision,
            )
        finally:
            elapsed = time.perf_counter() - t0
            with self._lock:
                self.completed_tasks += 1
                self.last_latency_sec = elapsed
            self.observer_agent.resume_watcher()

    def _loop(self) -> None:
        while not self._stop_evt.is_set():
            try:
                directive = self.directive_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                if isinstance(directive, DirectActionDirective):
                    self._run_direct(directive)
                else:
                    self._run_task(directive)
            except Exception as exc:
                self.controller._log_notice(
                    f"Executor error: {redact_sensitive_text(str(exc))}", True
                )
            finally:
                self.directive_queue.task_done()


class DualAgentRuntime:
    """Coordinates ObserverAgent (Agent 1) and ExecutorAgent (Agent 2) over a shared queue."""

    def __init__(
        self,
        controller: DesktopAssistantController,
        observer_fps: float = 1.5,
        min_diff_ratio: float = 0.01,
    ) -> None:
        self.controller = controller
        self.audit_log = controller.audit_log
        self.directive_queue: queue.Queue[TaskDirective | DirectActionDirective] = queue.Queue()
        self.observer_agent = ObserverAgent(
            controller=controller,
            directive_queue=self.directive_queue,
            fps=observer_fps,
            min_diff_ratio=min_diff_ratio,
            audit_log=self.audit_log,
        )
        self.executor_agent = ExecutorAgent(
            controller=controller,
            directive_queue=self.directive_queue,
            observer_agent=self.observer_agent,
            audit_log=self.audit_log,
        )
        self._running = False

    def start(self, enable_voice_stream: bool = True, prewarm_adapter: bool = True) -> None:
        if self._running:
            return
        self._running = True
        self.observer_agent.start(enable_voice_stream=enable_voice_stream)
        self.executor_agent.start(prewarm_adapter=prewarm_adapter)

    def submit(self, text: str, source: str = "text") -> str:
        return self.observer_agent.submit_text(text, source=source)

    def toggle_pause(self) -> None:
        self.controller.toggle_pause()

    def status(self) -> DualAgentStatus:
        return DualAgentStatus(
            running=self._running,
            observer_fps=self.observer_agent.fps,
            voice_listening=self.observer_agent.voice_listening,
            adapter_warm=self.executor_agent.adapter_warm,
            queue_depth=self.directive_queue.qsize(),
            completed_tasks=self.executor_agent.completed_tasks,
            last_latency_sec=self.executor_agent.last_latency_sec,
        )

    def stop(self, purge_frames: bool = True) -> None:
        self._running = False
        self.executor_agent.stop()
        self.observer_agent.stop(purge_frames=purge_frames)
        close_fn = getattr(self.controller.adapter, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass
        if purge_frames:
            self.controller.observer.cleanup()
