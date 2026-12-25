"""Zero-disk, 100% offline local RTX GPU voice + vision desktop assistant runtime.

Pipeline per spoken/typed command:
- Tier 0 (<50 ms, 0 VLM): Instant Reflex Router (`open calc`, `type ...`, `scroll`, shortcuts)
- Tier 1 (~120 ms, 0 VLM): Direct `click <element>` matched against active window `ps-warm` UIA
- Tier 2 (local RTX 4050, 0 disk PNGs): In-memory continuous `mss` frame stream (+ razor-sharp
  Set-of-Marks `[#ID]` drawn at VLM input resolution) sent straight to local Ollama/vLLM VLM
  over `127.0.0.1` -> safety-gated execution via live daemon (Violet AI Cursor) or local
  `Win32InputController`.
"""

from __future__ import annotations

import ctypes
import re
import sys
import threading
import time
from ctypes import wintypes
from dataclasses import asdict, dataclass
from typing import Any, Callable

import numpy as np
from PIL import Image

from .adapters.agy_cli import ModelUnavailableError
from .adapters.gemini_live_ws import LiveFrameRateLimiter, PcmAudioOutputPlayer, clamp_live_fps
from .adapters.local_openai import LocalOpenAIAdapter
from .audit import RedactedAuditLog
from .config import AssistantConfig
from .daemon import DEFAULT_STATE_PATH, send_daemon_request
from .direct_bridge import execute_actions, find_windows
from .dual_agent import parse_instant_command
from .hybrid_bridge import HybridAntigravityBridge, classify_hybrid_route
from .input_win32 import Win32InputController, is_escape_pressed
from .models import DesktopAction
from .safety import (
    ExecutionControl,
    SafetyAssessment,
    gate_actions_with_confirmation,
    redact_sensitive_text,
    validate_target_window,
)
from .screen import (
    compute_frame_diff_ratio,
    ensure_dpi_aware,
    enumerate_monitors,
    get_active_window_title,
    get_virtual_screen_bounds,
    grab_screen_image,
    list_visible_windows,
)
from .som import SomMark, annotate_set_of_marks
from .uia_win32 import PersistentUiaWorker, pick_best_element, query_window_elements_fast

HUD_WINDOW_TITLE = "Skydive-AGY Assistant"
CLOUD_LIVE_PRIVACY_WARNING = (
    "Privacy Warning: Unpaid/Free Tier GEMINI_API_KEY streams may be reviewed by humans "
    "to improve Google products — do NOT stream passwords, banking tabs, API keys, or private IDs."
)


def is_skydive_hud_title(title: str | None) -> bool:
    """Return True if `title` belongs to the Skydive Floating HUD window."""
    return (title or "").strip().lower().startswith("skydive-agy assistant")


_GLOBAL_SCREEN_QUERY_RE = re.compile(
    r"\b("
    r"desktop|show\s+desktop|taskbar|system\s+tray|notification\s+area|notification\s+center|"
    r"quick\s+settings|action\s+center|start\s+menu|start\s+button|"
    r"windows\s+(?:button|icon|logo|key)|"
    r"entire\s+screen|whole\s+screen|full\s+screen|all\s+screens|all\s+windows|"
    r"other\s+window|another\s+window|background\s+window|"
    r"second\s+monitor|other\s+monitor|left\s+monitor|right\s+monitor|primary\s+monitor|secondary\s+monitor|"
    r"display\s*\d|switch\s+to|what'?s\s+on\s+my\s+screen"
    r")\b",
    re.IGNORECASE,
)

_READ_ONLY_PREFIX_RE = re.compile(
    r"^\s*(?:please\s+|can\s+you\s+)?("
    r"describe|what(?:\s+is|'s|\s+are|\s+does)|which|where\s+is|"
    r"explain|summarize|summarise|tell\s+me|read|list|identify|count|inspect"
    r")\b",
    re.IGNORECASE,
)
_MUTATING_VERB_RE = re.compile(
    r"\b("
    r"click|double[\s\-]?click|right[\s\-]?click|press|tap|hit|push|toggle|"
    r"type|write|enter|input|fill|paste|copy|cut|undo|redo|"
    r"open|launch|close|quit|exit|minimize|maximize|restore|switch|focus|"
    r"drag|drop|draw|paint|sketch|scroll|swipe|move|point|hover|"
    r"select|pick|choose|clear|reset|save|delete|remove|uninstall|format|run|execute|submit|send"
    r")\b",
    re.IGNORECASE,
)
_READ_ONLY_ACTION_TYPES = frozenset({"speak", "done", "wait", "highlight"})


def is_read_only_query(command: str) -> bool:
    """Return True for pure informational/description prompts with no mutating action request."""
    text = (command or "").strip()
    if not text:
        return False
    return bool(_READ_ONLY_PREFIX_RE.search(text)) and not _MUTATING_VERB_RE.search(text)


def should_crop_active_window(command: str) -> bool:
    """Return True when a command targets the focused window rather than the whole desktop/monitor."""
    return not _GLOBAL_SCREEN_QUERY_RE.search(command or "")


def crop_image_to_rect(
    image: Image.Image,
    origin_x: int,
    origin_y: int,
    rect: tuple[int, int, int, int] | None,
    *,
    min_size: int = 80,
) -> tuple[Image.Image, int, int, bool]:
    """Crop an in-memory monitor image to a window rect in physical coords, or return unchanged."""
    if rect is None:
        return image, origin_x, origin_y, False
    fw, fh = image.size
    left = max(origin_x, int(rect[0]))
    top = max(origin_y, int(rect[1]))
    right = min(origin_x + fw, int(rect[2]))
    bottom = min(origin_y + fh, int(rect[3]))
    cw = right - left
    ch = bottom - top
    if cw < min_size or ch < min_size:
        return image, origin_x, origin_y, False
    win_area = max(1, (int(rect[2]) - int(rect[0])) * (int(rect[3]) - int(rect[1])))
    if (cw * ch) < win_area * 0.5:
        return image, origin_x, origin_y, False
    if cw >= int(fw * 0.98) and ch >= int(fh * 0.98):
        return image, origin_x, origin_y, False
    cropped = image.crop((left - origin_x, top - origin_y, right - origin_x, bottom - origin_y))
    return cropped, left, top, True


def _get_foreground_hwnd() -> int:
    if sys.platform != "win32":
        return 0
    try:
        user32 = ctypes.windll.user32
        user32.GetForegroundWindow.restype = wintypes.HWND
        return int(user32.GetForegroundWindow() or 0)
    except Exception:
        return 0


def _get_foreground_rect(hwnd: int | None = None) -> tuple[int, int, int, int] | None:
    if sys.platform != "win32":
        return None
    try:
        user32 = ctypes.windll.user32
        user32.GetForegroundWindow.restype = wintypes.HWND
        user32.IsWindow.argtypes = [wintypes.HWND]
        user32.IsWindow.restype = wintypes.BOOL
        user32.IsIconic.argtypes = [wintypes.HWND]
        user32.IsIconic.restype = wintypes.BOOL
        user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
        user32.GetWindowRect.restype = wintypes.BOOL
        target = wintypes.HWND(int(hwnd)) if hwnd else user32.GetForegroundWindow()
        if not target or not user32.IsWindow(target) or user32.IsIconic(target):
            return None
        rect = wintypes.RECT()
        if not user32.GetWindowRect(target, ctypes.byref(rect)):
            return None
        left, top, right, bottom = int(rect.left), int(rect.top), int(rect.right), int(rect.bottom)
        if right - left < 80 or bottom - top < 80:
            return None
        return (left, top, right, bottom)
    except Exception:
        return None


def _get_active_monitor_bbox(hwnd: int | None = None) -> tuple[int, int, int, int] | None:
    """Return physical (left, top, right, bottom) of the monitor holding the foreground window."""
    monitors = enumerate_monitors()
    if not monitors:
        return None
    if sys.platform == "win32":
        try:
            user32 = ctypes.windll.user32
            user32.GetForegroundWindow.restype = wintypes.HWND
            user32.MonitorFromWindow.argtypes = [wintypes.HWND, wintypes.DWORD]
            user32.MonitorFromWindow.restype = wintypes.HMONITOR
            user32.GetMonitorInfoW.argtypes = [wintypes.HMONITOR, ctypes.c_void_p]
            user32.GetMonitorInfoW.restype = wintypes.BOOL
            target_hwnd = int(hwnd) if hwnd else int(user32.GetForegroundWindow() or 0)
            if target_hwnd:
                class _MINFO(ctypes.Structure):
                    _fields_ = [
                        ("cbSize", wintypes.DWORD),
                        ("rcMonitor", wintypes.RECT),
                        ("rcWork", wintypes.RECT),
                        ("dwFlags", wintypes.DWORD),
                    ]
                hmon = user32.MonitorFromWindow(wintypes.HWND(target_hwnd), 2)  # MONITOR_DEFAULTTONEAREST
                if hmon:
                    mi = _MINFO()
                    mi.cbSize = ctypes.sizeof(_MINFO)
                    if user32.GetMonitorInfoW(wintypes.HMONITOR(hmon), ctypes.byref(mi)):
                        return (
                            int(mi.rcMonitor.left),
                            int(mi.rcMonitor.top),
                            int(mi.rcMonitor.right),
                            int(mi.rcMonitor.bottom),
                        )
        except Exception:
            pass
    fg = _get_foreground_rect()
    if fg is not None:
        cx = (fg[0] + fg[2]) // 2
        cy = (fg[1] + fg[3]) // 2
        for m in monitors:
            if m.left <= cx < m.right and m.top <= cy < m.bottom:
                return (m.left, m.top, m.right, m.bottom)
    primary = next((m for m in monitors if m.is_primary), monitors[0])
    return (primary.left, primary.top, primary.right, primary.bottom)


def _fast_thumb(rgb: Image.Image) -> np.ndarray:
    """Sub-millisecond stride-sampled thumbnail array for RAM frame-diff checks."""
    arr = np.asarray(rgb, dtype=np.uint8)
    h, w = arr.shape[:2]
    sy = max(1, h // 90)
    sx = max(1, w // 160)
    return arr[::sy, ::sx]


@dataclass(frozen=True)
class TurnResult:
    """Structured result and per-stage latency telemetry for one local GPU turn."""

    ok: bool
    tier: str
    command: str
    spoken_response: str
    executed: tuple[str, ...]
    blocked_high_risk: bool = False
    error: str = ""
    capture_ms: int = 0
    capture_age_ms: int = 0
    from_stream: bool = False
    som_count: int = 0
    uia_ms: int = 0
    vlm_ms: int = 0
    act_ms: int = 0
    total_ms: int = 0
    escalated_to_agy: bool = False
    escalation_reason: str = ""
    agy_ms: int = 0
    agy_model: str = ""
    steps_executed: int = 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BufferedFrame:
    """Latest frame held strictly in RAM (zero disk PNG writes)."""

    image: Image.Image
    origin_x: int
    origin_y: int
    diff_ratio: float
    capture_ms: int
    captured_at: float
    verified_at: float = 0.0
    hwnd: int = 0


class InMemoryFrameBuffer:
    """Captures desktop frames strictly in RAM (`mss`) with optional live background streaming."""

    def __init__(
        self,
        *,
        all_screens: bool = False,
        active_monitor: bool = True,
        crop_active_window: bool = False,
        min_diff_ratio: float = 0.002,
        grab_fn: Callable[[], Image.Image] | None = None,
        external_window_provider: Callable[[], tuple[int, str]] | None = None,
    ) -> None:
        self.all_screens = all_screens
        self.active_monitor = active_monitor
        self.crop_active_window = crop_active_window
        self.min_diff_ratio = max(0.0, float(min_diff_ratio))
        self._grab_fn = grab_fn
        self._external_window_provider = external_window_provider
        self._last_external_hwnd: int = 0
        self._prev_thumb: np.ndarray | None = None
        self.captures = 0
        self.changed_captures = 0
        self.last_capture_ms = 0
        self.last_diff_ratio = 0.0
        self._generation = 0
        self._lock = threading.Lock()
        self._latest: BufferedFrame | None = None
        self._stream_stop = threading.Event()
        self._stream_thread: threading.Thread | None = None
        self._stream_started_at = 0.0
        self._tls = threading.local()
        self._mss_handles: list[Any] = []
        self._mss_lock = threading.Lock()

    @property
    def is_streaming(self) -> bool:
        return bool(self._stream_thread is not None and self._stream_thread.is_alive())

    def _get_thread_mss(self) -> Any | None:
        sct = getattr(self._tls, "sct", None)
        if sct is not None:
            return sct
        try:
            import mss  # type: ignore[import-not-found]

            mss_cls = getattr(mss, "MSS", mss.mss)
            sct = mss_cls()
            self._tls.sct = sct
            with self._mss_lock:
                self._mss_handles.append(sct)
            return sct
        except Exception:
            return None

    def _resolve_external_fg_hwnd(self) -> int:
        fg = _get_foreground_hwnd()
        title = get_active_window_title()
        if title and is_skydive_hud_title(title):
            if self._external_window_provider is not None:
                try:
                    prov_hwnd, prov_title = self._external_window_provider()
                    if prov_hwnd and not is_skydive_hud_title(prov_title):
                        self._last_external_hwnd = int(prov_hwnd)
                        return int(prov_hwnd)
                except Exception:
                    pass
            return self._last_external_hwnd
        if fg:
            self._last_external_hwnd = fg
        return fg

    def _resolve_capture_bbox(self) -> tuple[tuple[int, int, int, int] | None, int, int]:
        if self.all_screens:
            b = get_virtual_screen_bounds()
            return (b.left, b.top, b.right, b.bottom), b.left, b.top
        ext_hwnd = self._resolve_external_fg_hwnd()
        if self.crop_active_window:
            fg = _get_foreground_rect(hwnd=ext_hwnd or None)
            if fg is not None:
                b = get_virtual_screen_bounds()
                left = max(b.left, fg[0])
                top = max(b.top, fg[1])
                right = min(b.right, fg[2])
                bottom = min(b.bottom, fg[3])
                if right - left >= 80 and bottom - top >= 80:
                    return (left, top, right, bottom), left, top
        if self.active_monitor:
            mb = _get_active_monitor_bbox(hwnd=ext_hwnd or None)
            if mb is not None:
                return mb, mb[0], mb[1]
        return None, 0, 0

    def _grab_once(self) -> tuple[Image.Image, int, int]:
        if self._grab_fn is not None:
            rgb = self._grab_fn()
            if rgb.mode != "RGB":
                rgb = rgb.convert("RGB")
            return rgb, 0, 0
        ensure_dpi_aware()
        bbox, origin_x, origin_y = self._resolve_capture_bbox()
        sct = self._get_thread_mss()
        if sct is not None:
            try:
                if bbox is not None:
                    left, top, right, bottom = bbox
                    region = {
                        "left": left,
                        "top": top,
                        "width": max(1, right - left),
                        "height": max(1, bottom - top),
                    }
                    shot = sct.grab(region)
                else:
                    mon = sct.monitors[0] if self.all_screens else sct.monitors[1]
                    origin_x, origin_y = int(mon.get("left", 0)), int(mon.get("top", 0))
                    shot = sct.grab(mon)
                return Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX"), origin_x, origin_y
            except Exception:
                # Drop broken handle so next capture re-initializes cleanly.
                try:
                    sct.close()
                except Exception:
                    pass
                self._tls.sct = None
        rgb = grab_screen_image(bbox=bbox, all_screens=self.all_screens)
        return rgb, origin_x, origin_y

    def capture(self, *, force: bool = True) -> tuple[Image.Image | None, int, int, float, int]:
        """Return (image_or_None_if_unchanged, origin_x, origin_y, diff_ratio, capture_ms)."""
        with self._lock:
            gen = self._generation
        fg_hwnd = 0 if self._grab_fn is not None else self._resolve_external_fg_hwnd()
        t0 = time.perf_counter()
        rgb, origin_x, origin_y = self._grab_once()
        thumb = _fast_thumb(rgb)
        with self._lock:
            elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
            if self._generation != gen:
                # An action called invalidate() while this grab was in flight; never cache stale pixels.
                if not force:
                    return None, origin_x, origin_y, 1.0, elapsed_ms
                return rgb, origin_x, origin_y, 1.0, elapsed_ms
            diff = compute_frame_diff_ratio(self._prev_thumb, thumb)
            self._prev_thumb = thumb
            self.captures += 1
            self.last_capture_ms = elapsed_ms
            self.last_diff_ratio = diff
            geom_changed = (
                self._latest is None
                or (self._latest.origin_x, self._latest.origin_y) != (origin_x, origin_y)
                or self._latest.image.size != rgb.size
                or self._latest.hwnd != fg_hwnd
            )
            changed = diff >= self.min_diff_ratio or geom_changed
            now_mono = time.monotonic()
            if changed:
                self.changed_captures += 1
                self._latest = BufferedFrame(
                    image=rgb,
                    origin_x=origin_x,
                    origin_y=origin_y,
                    diff_ratio=diff,
                    capture_ms=elapsed_ms,
                    captured_at=now_mono,
                    verified_at=now_mono,
                    hwnd=fg_hwnd,
                )
            elif self._latest is not None:
                # Frame unchanged: keep the cached image object and refresh verified_at
                # so a static desktop stays hot in RAM instead of expiring after max_age_sec.
                prev = self._latest
                self._latest = BufferedFrame(
                    image=prev.image,
                    origin_x=prev.origin_x,
                    origin_y=prev.origin_y,
                    diff_ratio=diff,
                    capture_ms=elapsed_ms,
                    captured_at=prev.captured_at,
                    verified_at=now_mono,
                    hwnd=prev.hwnd,
                )
        if not force and not changed:
            return None, origin_x, origin_y, diff, elapsed_ms
        return rgb, origin_x, origin_y, diff, elapsed_ms

    def get_latest(self, max_age_sec: float = 1.0) -> tuple[BufferedFrame | None, int]:
        """Return the hot in-memory streamed frame if fresh enough, plus its age in ms."""
        with self._lock:
            latest = self._latest
        if latest is None:
            return None, 0
        ref = latest.verified_at or latest.captured_at
        age_sec = max(0.0, time.monotonic() - ref)
        age_ms = int(round(age_sec * 1000))
        if age_sec > max_age_sec:
            return None, age_ms
        return latest, age_ms

    def start_stream(self, fps: float = 6.0) -> bool:
        """Start continuous zero-disk RAM capture so frames are hot when commands arrive."""
        if self._stream_thread is not None and self._stream_thread.is_alive():
            return True
        interval = 1.0 / max(0.5, min(30.0, float(fps)))
        self._stream_stop.clear()
        self._stream_started_at = time.monotonic()

        def _loop() -> None:
            while not self._stream_stop.is_set():
                t0 = time.perf_counter()
                try:
                    self.capture(force=False)
                except Exception:
                    time.sleep(0.1)
                spent = time.perf_counter() - t0
                remaining = interval - spent
                if remaining > 0:
                    self._stream_stop.wait(remaining)

        self._stream_thread = threading.Thread(target=_loop, daemon=True)
        self._stream_thread.start()
        return True

    def stop_stream(self) -> None:
        self._stream_stop.set()
        if self._stream_thread is not None:
            self._stream_thread.join(timeout=2.0)
            self._stream_thread = None

    def stream_stats(self) -> dict[str, Any]:
        elapsed = max(0.001, time.monotonic() - self._stream_started_at) if self._stream_started_at else 0.0
        with self._lock:
            return {
                "streaming": bool(self._stream_thread is not None and self._stream_thread.is_alive()),
                "captures": self.captures,
                "changed_captures": self.changed_captures,
                "avg_fps": round(self.captures / elapsed, 2) if elapsed > 0 else 0.0,
                "last_capture_ms": self.last_capture_ms,
                "last_diff_ratio": round(self.last_diff_ratio, 5),
            }

    def invalidate(self) -> None:
        """Mark the cached frame stale after an OS action so the next turn sees fresh pixels."""
        with self._lock:
            self._generation += 1
            self._latest = None
            self._prev_thumb = None

    def close(self) -> None:
        self.stop_stream()
        with self._mss_lock:
            handles = list(self._mss_handles)
            self._mss_handles.clear()
        for h in handles:
            try:
                h.close()
            except Exception:
                pass
        self._tls.sct = None


class LocalGpuRealtimeRuntime:
    """Coordinates Tier 0 Reflex -> Tier 1 UIA -> Tier 2 Zero-Disk Local VLM safely."""

    def __init__(
        self,
        config: AssistantConfig | None = None,
        *,
        adapter: LocalOpenAIAdapter | None = None,
        frame_buffer: InMemoryFrameBuffer | None = None,
        uia_worker: PersistentUiaWorker | None = None,
        dry_run: bool = False,
        overlay: bool = True,
        use_som: bool = True,
        use_daemon: bool = True,
        confirm_high_risk: bool = False,
        all_screens: bool = False,
        crop_active_window: bool = False,
        auto_crop_window: bool = True,
        max_vlm_width: int = 960,
        allow_read_only_uia_in_dry_run: bool | None = None,
        control: ExecutionControl | None = None,
        brain_mode: str = "local",
        agy_bridge: HybridAntigravityBridge | None = None,
        use_local_caption_for_agy: bool = True,
        agy_vision_fallback: bool = False,
        max_agy_steps: int = 5,
        confirm_callback: Callable[[DesktopAction, SafetyAssessment], bool] | None = None,
        overlay_proxy: Any | None = None,
        external_window_provider: Callable[[], tuple[int, str]] | None = None,
        voice_to_agy: bool = False,
        on_stop_speaking: Callable[[], None] | None = None,
        on_cancel_confirmation: Callable[[], None] | None = None,
        live_transport: str = "local",
        live_adapter: Any | None = None,
        live_audio: bool = False,
        live_fps: float = 1.0,
        on_privacy_notice: Callable[[str], None] | None = None,
        allow_fast_reflexes_in_agy: bool = False,
    ) -> None:
        normalized_brain = (brain_mode or "local").strip().lower()
        if normalized_brain not in {"local", "hybrid", "antigravity"}:
            raise ValueError(
                f"Unsupported brain_mode {brain_mode!r}; expected 'local', 'hybrid', or 'antigravity'."
            )
        normalized_transport = (live_transport or "local").strip().lower()
        if normalized_transport not in {"local", "ws", "webrtc"}:
            raise ValueError(
                f"Unsupported live_transport {live_transport!r}; expected 'local', 'ws', or 'webrtc'."
            )
        self.live_transport = normalized_transport
        self.live_adapter = live_adapter
        self.live_audio = bool(live_audio)
        self.live_fps = clamp_live_fps(live_fps)
        self.allow_fast_reflexes_in_agy = bool(allow_fast_reflexes_in_agy)
        self._live_frame_limiter = LiveFrameRateLimiter(self.live_fps)
        self._on_privacy_notice = on_privacy_notice
        self._cloud_privacy_notified = False
        self._live_audio_player: PcmAudioOutputPlayer | None = None
        self.config = config or AssistantConfig(adapter="local-vlm", local_vlm_api="ollama")
        self.adapter = adapter or LocalOpenAIAdapter(self.config)
        self.frame_buffer = frame_buffer or InMemoryFrameBuffer(
            all_screens=all_screens,
            crop_active_window=crop_active_window,
            external_window_provider=external_window_provider,
        )
        self.uia_worker = uia_worker or PersistentUiaWorker()
        self.dry_run = dry_run
        self.overlay = overlay
        self.use_som = use_som
        self.use_daemon = use_daemon
        self.confirm_high_risk = confirm_high_risk
        self.auto_crop_window = bool(auto_crop_window)
        self.max_vlm_width = max(320, int(max_vlm_width))
        self.allow_read_only_uia_in_dry_run = (
            (self.frame_buffer._grab_fn is None)
            if allow_read_only_uia_in_dry_run is None
            else bool(allow_read_only_uia_in_dry_run)
        )
        self.control = control or ExecutionControl()
        self.brain_mode = normalized_brain
        self.agy_bridge = agy_bridge
        self.use_local_caption_for_agy = bool(use_local_caption_for_agy)
        self.agy_vision_fallback = bool(agy_vision_fallback)
        self.max_agy_steps = max(1, int(max_agy_steps))
        self.confirm_callback = confirm_callback
        self.overlay_proxy = overlay_proxy
        self._external_window_provider = external_window_provider
        self._voice_to_agy = bool(voice_to_agy)
        self._on_stop_speaking = on_stop_speaking
        self._on_cancel_confirmation = on_cancel_confirmation
        self._last_external_hwnd: int = 0
        self._last_external_title: str = ""
        self.audit = RedactedAuditLog()
        self.history: list[str] = []
        self._cmd_lock = threading.Lock()

    @property
    def voice_to_agy(self) -> bool:
        return self._voice_to_agy

    def set_voice_to_agy(self, enabled: bool) -> None:
        self._voice_to_agy = bool(enabled)

    def set_brain_mode(self, mode: str) -> None:
        normalized = (mode or "local").strip().lower()
        if normalized not in {"local", "hybrid", "antigravity"}:
            raise ValueError(
                f"Unsupported brain_mode {mode!r}; expected 'local', 'hybrid', or 'antigravity'."
            )
        self.brain_mode = normalized

    def set_live_transport(
        self,
        transport: str,
        *,
        live_model: str | None = None,
        live_audio: bool | None = None,
    ) -> str:
        from dataclasses import replace

        normalized = (transport or "local").strip().lower()
        if normalized not in {"local", "ws", "webrtc"}:
            raise ValueError(
                f"Unsupported live_transport {transport!r}; expected 'local', 'ws', or 'webrtc'."
            )
        self._stop_live_audio()
        self.live_transport = normalized
        self.live_adapter = None
        if live_audio is not None:
            self.live_audio = bool(live_audio)
        self.config = replace(
            self.config,
            live_transport=normalized,
            live_ws_model=(live_model if live_model is not None else self.config.live_ws_model),
            live_audio=self.live_audio,
        )
        return normalized

    def _stop_live_audio(self) -> None:
        player = self._live_audio_player
        if player is not None:
            try:
                player.stop()
            except Exception:
                pass

    def _play_live_audio_chunk(self, pcm_bytes: bytes, sample_rate: int = 24000) -> None:
        if not self.live_audio or not pcm_bytes:
            return
        if self._live_audio_player is None or self._live_audio_player.sample_rate != int(sample_rate):
            self._live_audio_player = PcmAudioOutputPlayer(sample_rate=int(sample_rate))
        self._live_audio_player.write(pcm_bytes)

    def toggle_pause(self) -> bool:
        if self.control.paused:
            self.control.resume()
        else:
            self.control.pause("Paused by user.")
            self._stop_live_audio()
            if self._on_stop_speaking is not None:
                try:
                    self._on_stop_speaking()
                except Exception:
                    pass
        return self.control.paused

    def trigger_barge_in(self, reason: str = "Stopped by user barge-in.") -> int:
        if self._on_cancel_confirmation is not None:
            try:
                self._on_cancel_confirmation()
            except Exception:
                pass
        rev = self.control.bump_revision()
        self._stop_live_audio()
        if self._on_stop_speaking is not None:
            try:
                self._on_stop_speaking()
            except Exception:
                pass
        self.control.stop(reason)
        return rev

    def barge_in_and_handle(self, raw_text: str, *, source: str = "voice") -> TurnResult:
        if self._on_cancel_confirmation is not None:
            try:
                self._on_cancel_confirmation()
            except Exception:
                pass
        rev = self.control.bump_revision()
        self._stop_live_audio()
        if self._on_stop_speaking is not None:
            try:
                self._on_stop_speaking()
            except Exception:
                pass
        self.control.stop("Interrupted by new command.")
        with self._cmd_lock:
            if self.control.revision != rev:
                return TurnResult(
                    ok=False,
                    tier="aborted",
                    command=(raw_text or "").strip(),
                    spoken_response="",
                    executed=(),
                    error="Cancelled stale barge-in command.",
                )
            self.control.reset()
            return self._handle_command_locked(raw_text, source=source, expected_revision=rev)

    def _resolve_target_window(self, allow_live_meta: bool) -> tuple[int, str]:
        if not allow_live_meta:
            return 0, ""
        fg_hwnd = _get_foreground_hwnd() if self.frame_buffer._grab_fn is None else 0
        fg_title = get_active_window_title()
        if fg_title and not is_skydive_hud_title(fg_title):
            if fg_hwnd:
                self._last_external_hwnd = fg_hwnd
                self._last_external_title = fg_title
                return fg_hwnd, fg_title
            return 0, fg_title
        if self._external_window_provider is not None:
            try:
                prov_hwnd, prov_title = self._external_window_provider()
                if prov_hwnd and not is_skydive_hud_title(prov_title):
                    self._last_external_hwnd = int(prov_hwnd)
                    self._last_external_title = str(prov_title or "")
                    return self._last_external_hwnd, self._last_external_title
            except Exception:
                pass
        if self._last_external_hwnd and not is_skydive_hud_title(self._last_external_title):
            return self._last_external_hwnd, self._last_external_title
        try:
            for win in find_windows(limit=12):
                if not win.is_minimized and not is_skydive_hud_title(win.title):
                    self._last_external_hwnd = int(win.hwnd)
                    self._last_external_title = win.title
                    return int(win.hwnd), win.title
        except Exception:
            pass
        if fg_hwnd and not is_skydive_hud_title(fg_title):
            return fg_hwnd, ""
        return 0, ""

    def _restore_external_focus_for_keys(self) -> None:
        if self.dry_run or sys.platform != "win32":
            return
        if not is_skydive_hud_title(get_active_window_title()):
            return
        target_hwnd = self._last_external_hwnd
        if not target_hwnd:
            target_hwnd, _ = self._resolve_target_window(True)
        if not target_hwnd:
            return
        try:
            user32 = ctypes.windll.user32
            user32.IsWindow.argtypes = [wintypes.HWND]
            user32.IsWindow.restype = wintypes.BOOL
            user32.SetForegroundWindow.argtypes = [wintypes.HWND]
            user32.SetForegroundWindow.restype = wintypes.BOOL
            if user32.IsWindow(wintypes.HWND(target_hwnd)):
                user32.SetForegroundWindow(wintypes.HWND(target_hwnd))
                time.sleep(0.05)
        except Exception:
            pass

    def stop(self, reason: str = "Stopped by user.") -> None:
        """Request immediate stop for the current local runtime turn."""
        self._stop_live_audio()
        self.control.stop(reason)

    def reset_control(self) -> None:
        """Clear a prior stop/override flag before accepting new turns."""
        self.control.reset()

    def start_stream(self, fps: float = 6.0) -> bool:
        return self.frame_buffer.start_stream(fps=fps)

    def stop_stream(self) -> None:
        self.frame_buffer.stop_stream()

    def invalidate(self) -> None:
        """Delegate cache invalidation to the backing InMemoryFrameBuffer."""
        self.frame_buffer.invalidate()

    def close(self) -> None:
        self._stop_live_audio()
        self.frame_buffer.stop_stream()
        with self._cmd_lock:
            self.frame_buffer.close()
            self.uia_worker.close()
            if self.agy_bridge is not None:
                try:
                    self.agy_bridge.close()
                except Exception:
                    pass

    def _run_actions(self, actions: list[DesktopAction]) -> dict[str, Any]:
        if not self.control.wait_if_paused():
            reason = self.control.override_reason or "Stopped by user."
            return {"ok": False, "override_or_abort": True, "reason": reason, "executed": []}
        if self.control.stopped:
            reason = self.control.override_reason or "Stopped by user."
            return {"ok": False, "override_or_abort": True, "reason": reason, "executed": []}
        if not self.dry_run and is_escape_pressed():
            self.control.stop("Escape key pressed.")
            return {"ok": False, "override_or_abort": True, "reason": "Escape key pressed.", "executed": []}

        allowed, blocked_res = gate_actions_with_confirmation(
            actions,
            confirm_high_risk=self.confirm_high_risk,
            confirm_callback=self.confirm_callback,
            audit=self.audit,
        )
        if not allowed:
            assert blocked_res is not None
            return blocked_res

        if not self.control.wait_if_paused():
            reason = self.control.override_reason or "Stopped by user."
            return {"ok": False, "override_or_abort": True, "reason": reason, "executed": []}
        if self.control.stopped:
            reason = self.control.override_reason or "Stopped by user."
            return {"ok": False, "override_or_abort": True, "reason": reason, "executed": []}

        effective_confirm = bool(self.confirm_high_risk or (self.confirm_callback is not None))
        if any(a.type in ("type_text", "press_keys") for a in actions):
            self._restore_external_focus_for_keys()

        if self.use_daemon and self.overlay_proxy is None:
            payload = [
                {
                    "type": a.type,
                    **({"x": a.x} if a.x is not None else {}),
                    **({"y": a.y} if a.y is not None else {}),
                    **({"end_x": a.end_x} if a.end_x is not None else {}),
                    **({"end_y": a.end_y} if a.end_y is not None else {}),
                    **({"text": a.text} if a.text is not None else {}),
                    **({"keys": list(a.keys)} if a.keys else {}),
                    **({"scroll_delta": a.scroll_delta} if a.scroll_delta is not None else {}),
                    **({"app_name": a.app_name} if a.app_name else {}),
                    **({"duration_ms": a.duration_ms} if a.duration_ms is not None else {}),
                    **({"box": list(a.box)} if a.box is not None else {}),
                    **({"label": a.label} if a.label else {}),
                    **({"target_window": a.target_window} if a.target_window else {}),
                    **({"requires_confirmation": True} if a.requires_confirmation else {}),
                }
                for a in actions
            ]
            resp = send_daemon_request(
                DEFAULT_STATE_PATH,
                "act",
                {
                    "actions": payload,
                    "dry_run": self.dry_run,
                    "turbo": True,
                    "overlay": self.overlay,
                    "confirm_high_risk": effective_confirm,
                },
                timeout_sec=25.0,
            )
            if resp is not None:
                if not self.dry_run and resp.get("executed"):
                    self.frame_buffer.invalidate()
                return resp
        actuator = Win32InputController(
            dry_run=self.dry_run,
            control=self.control,
            use_virtual_screen=True,
            redact_logs=True,
            default_glide_sec=0.04,
        )
        res = execute_actions(
            actions,
            dry_run=self.dry_run,
            turbo=True,
            confirm_high_risk=effective_confirm,
            overlay=bool(self.overlay),
            external_overlay=(self.overlay_proxy if self.overlay else None),
            external_pump=(lambda: None) if (self.overlay_proxy is not None and self.overlay) else None,
            actuator=actuator,
            audit=self.audit,
        )
        if not self.dry_run and res.get("executed"):
            self.frame_buffer.invalidate()
        return res

    def _try_direct_uia_click(
        self, text: str, active_window: str, hwnd: int | None = None
    ) -> tuple[TurnResult | None, int]:
        lower = text.strip().lower().rstrip(".!?")
        target = ""
        for prefix in ("click ", "press ", "tap ", "hit "):
            if lower.startswith(prefix):
                target = text.strip()[len(prefix) :].strip().rstrip(".!?")
                break
        if not target or (not active_window and not hwnd) or len(target) > 60:
            return None, 0
        # Strip harmless spoken filler words so "click the Three button" stays in Tier 1 (~40 ms).
        t_low = target.lower()
        for lead in ("on the ", "the ", "on "):
            if t_low.startswith(lead):
                target = target[len(lead) :].strip()
                t_low = target.lower()
                break
        for tail in (" button", " link", " tab"):
            if t_low.endswith(tail) and len(target) > len(tail):
                target = target[: -len(tail)].strip()
                break
        if not target or len(target) > 40:
            return None, 0

        t0 = time.perf_counter()
        try:
            _wm, elems, _bk, uia_ms = query_window_elements_fast(
                active_window,
                hwnd=hwnd,
                name_filter=target,
                limit=25,
                worker=self.uia_worker,
                focus=False,
            )
        except Exception:
            return None, int(round((time.perf_counter() - t0) * 1000))
        best = pick_best_element(elems, target)
        if best is None:
            return None, uia_ms

        action = DesktopAction(type="click", x=best.x, y=best.y, label=best.name)
        res = self._run_actions([action])
        act_ms = int(res.get("elapsed_ms", 0))
        executed = tuple(str(x) for x in res.get("executed", []))
        return (
            TurnResult(
                ok=bool(res.get("ok")),
                tier="tier1-uia",
                command=text,
                spoken_response=f"Clicked {best.name}.",
                executed=executed,
                blocked_high_risk=bool(res.get("blocked_high_risk", False)),
                error=redact_sensitive_text(str(res.get("reason") or res.get("error", ""))),
                uia_ms=uia_ms,
                act_ms=act_ms,
            ),
            uia_ms,
        )

    def handle_command(
        self,
        raw_text: str,
        *,
        source: str = "text",
        expected_revision: int | None = None,
    ) -> TurnResult:
        with self._cmd_lock:
            return self._handle_command_locked(
                raw_text,
                source=source,
                expected_revision=expected_revision,
            )

    def _capture_ram_context(
        self,
        cmd: str,
        allow_live_meta: bool,
        *,
        force_fresh: bool = False,
        initial_fg_hwnd: int | None = None,
        initial_active_win: str | None = None,
    ) -> tuple[Image.Image, int, int, float, float, int, int, bool, list[SomMark], int, int, str]:
        if initial_fg_hwnd is not None and initial_active_win is not None:
            fg_hwnd = initial_fg_hwnd
            active_win = initial_active_win
        elif initial_fg_hwnd is not None or initial_active_win is not None:
            resolved_hwnd, resolved_win = self._resolve_target_window(allow_live_meta)
            fg_hwnd = initial_fg_hwnd if initial_fg_hwnd is not None else resolved_hwnd
            active_win = initial_active_win if initial_active_win is not None else resolved_win
        else:
            fg_hwnd, active_win = self._resolve_target_window(allow_live_meta)
        from_stream = False
        capture_age_ms = 0
        can_reuse = False
        latest: BufferedFrame | None = None
        if not force_fresh:
            latest, age_ms = self.frame_buffer.get_latest(max_age_sec=1.0)
            can_reuse = latest is not None and self.frame_buffer.is_streaming
            if can_reuse and latest is not None and self.frame_buffer._grab_fn is None:
                if fg_hwnd and latest.hwnd != fg_hwnd:
                    can_reuse = False
                elif self.frame_buffer.active_monitor and not self.frame_buffer.all_screens and not self.frame_buffer.crop_active_window:
                    cur_mb = _get_active_monitor_bbox(hwnd=fg_hwnd or None)
                    if cur_mb is not None and (latest.origin_x, latest.origin_y) != (cur_mb[0], cur_mb[1]):
                        can_reuse = False
        if can_reuse and latest is not None:
            img = latest.image
            origin_x, origin_y = latest.origin_x, latest.origin_y
            capture_ms = 0
            capture_age_ms = age_ms
            from_stream = True
        else:
            img_opt, origin_x, origin_y, _diff, capture_ms = self.frame_buffer.capture(force=True)
            assert img_opt is not None
            img = img_opt

        if (
            self.auto_crop_window
            and not self.frame_buffer.crop_active_window
            and not self.frame_buffer.all_screens
            and self.frame_buffer._grab_fn is None
            and fg_hwnd
            and should_crop_active_window(cmd)
        ):
            fg_rect = _get_foreground_rect(hwnd=fg_hwnd)
            img, origin_x, origin_y, _did_crop = crop_image_to_rect(img, origin_x, origin_y, fg_rect)

        orig_w, orig_h = img.size
        scale_x = 1.0
        scale_y = 1.0
        if self.max_vlm_width > 0 and orig_w > self.max_vlm_width:
            new_w = int(self.max_vlm_width)
            new_h = max(1, int(round(orig_h * (new_w / orig_w))))
            img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
            scale_x = orig_w / float(new_w)
            scale_y = orig_h / float(new_h)

        marks: list[SomMark] = []
        uia_ms = 0
        if self.use_som and (active_win or fg_hwnd):
            try:
                _wm, elems, _bk, more_uia_ms = query_window_elements_fast(
                    active_win,
                    hwnd=fg_hwnd or None,
                    limit=60,
                    worker=self.uia_worker,
                    focus=False,
                )
                uia_ms += more_uia_ms
                # Stamp badges AFTER downscaling so mark numbers stay razor-sharp for small VLMs.
                img, marks = annotate_set_of_marks(
                    img,
                    elems,
                    origin_x=origin_x,
                    origin_y=origin_y,
                    scale_x=scale_x,
                    scale_y=scale_y,
                    max_marks=60,
                )
            except Exception:
                marks = []
        return img, origin_x, origin_y, scale_x, scale_y, capture_ms, capture_age_ms, from_stream, marks, uia_ms, fg_hwnd, active_win

    def _run_tier3_antigravity(
        self,
        cmd: str,
        *,
        orig_cmd: str,
        allow_live_meta: bool,
        img: Image.Image,
        origin_x: int,
        origin_y: int,
        scale_x: float,
        scale_y: float,
        capture_ms: int,
        capture_age_ms: int,
        from_stream: bool,
        marks: list[SomMark],
        uia_ms: int,
        active_win: str,
        escalation_reason: str,
        t_all: float,
        prior_vlm_ms: int = 0,
        local_caption: str = "",
        expected_revision: int | None = None,
    ) -> TurnResult:
        assert self.agy_bridge is not None
        total_capture_ms = capture_ms
        total_uia_ms = uia_ms
        total_vlm_ms = prior_vlm_ms
        total_agy_ms = 0
        total_act_ms = 0
        all_executed: list[str] = []
        last_spoken = ""
        last_model = ""
        last_error = ""
        blocked_high_risk = False
        steps_done = 0
        cur_img = img
        cur_ox, cur_oy = origin_x, origin_y
        cur_sx, cur_sy = scale_x, scale_y
        cur_marks = marks
        cur_active = active_win
        cur_from_stream = from_stream
        cur_age_ms = capture_age_ms
        cur_caption = local_caption
        caption_attempted = bool(local_caption)
        prev_window = ""
        prev_marks: list[SomMark] | None = None
        last_action_result = ""
        step_diff_ratio: float | None = None

        visible_wins: list[str] = []
        if allow_live_meta:
            try:
                visible_wins = [w for w in list_visible_windows(limit=10) if not is_skydive_hud_title(w)]
            except Exception:
                visible_wins = []

        ok = True
        for step_idx in range(1, self.max_agy_steps + 1):
            if not self.control.wait_if_paused():
                ok = False
                last_error = self.control.override_reason or "Stopped by user."
                break
            if expected_revision is not None and self.control.revision != expected_revision:
                ok = False
                last_error = "Cancelled stale task due to newer user steering revision."
                break
            if self.control.stopped:
                ok = False
                last_error = self.control.override_reason or "Stopped by user."
                break
            if not self.dry_run and is_escape_pressed():
                self.control.stop("Escape key pressed.")
                ok = False
                last_error = "Escape key pressed."
                break

            if step_idx > 1:
                prev_img = cur_img
                (
                    cur_img,
                    cur_ox,
                    cur_oy,
                    cur_sx,
                    cur_sy,
                    step_cap_ms,
                    _step_age,
                    _step_stream,
                    cur_marks,
                    step_uia_ms,
                    _fg,
                    cur_active,
                ) = self._capture_ram_context(cmd, allow_live_meta, force_fresh=True)
                total_capture_ms += step_cap_ms
                total_uia_ms += step_uia_ms
                cur_caption = ""
                caption_attempted = False
                try:
                    step_diff_ratio = compute_frame_diff_ratio(_fast_thumb(prev_img), _fast_thumb(cur_img))
                except Exception:
                    step_diff_ratio = None

            if self.use_local_caption_for_agy and not caption_attempted and (len(cur_marks) < 8 or step_idx == 1):
                caption_attempted = True
                try:
                    cur_caption, cap_ms = self.agy_bridge.describe_frame_locally(
                        cur_img,
                        cur_active,
                        cur_marks,
                        self.adapter,
                        detailed=(len(cur_marks) < 3),
                    )
                except TypeError as exc:
                    if "unexpected keyword argument" not in str(exc):
                        raise
                    cur_caption, cap_ms = self.agy_bridge.describe_frame_locally(
                        cur_img,
                        cur_active,
                        cur_marks,
                        self.adapter,
                    )
                total_vlm_ms += cap_ms

            eph_path = None
            if self.agy_vision_fallback and len(cur_marks) < 3:
                try:
                    self.config.frames_dir.mkdir(parents=True, exist_ok=True)
                    eph_path = self.config.frames_dir / f"frame_hybrid_{int(time.time() * 1000)}.png"
                    cur_img.save(eph_path, format="PNG")
                except Exception:
                    eph_path = None

            t_agy = time.perf_counter()
            try:
                try:
                    step, last_model = self.agy_bridge.plan_from_ram_state(
                        cmd,
                        active_window=cur_active,
                        visible_windows=visible_wins,
                        marks=cur_marks,
                        history=self.history,
                        local_scene_caption=cur_caption,
                        origin_x=cur_ox,
                        origin_y=cur_oy,
                        scale_x=cur_sx,
                        scale_y=cur_sy,
                        image_size=cur_img.size,
                        step_index=step_idx,
                        ephemeral_frame_path=eph_path,
                        previous_window=prev_window,
                        previous_marks=prev_marks,
                        last_action_result=last_action_result,
                        frame_diff_ratio=step_diff_ratio,
                    )
                except TypeError as exc:
                    if "unexpected keyword argument" not in str(exc):
                        raise
                    step, last_model = self.agy_bridge.plan_from_ram_state(
                        cmd,
                        active_window=cur_active,
                        visible_windows=visible_wins,
                        marks=cur_marks,
                        history=self.history,
                        local_scene_caption=cur_caption,
                        origin_x=cur_ox,
                        origin_y=cur_oy,
                        scale_x=cur_sx,
                        scale_y=cur_sy,
                        image_size=cur_img.size,
                        step_index=step_idx,
                        ephemeral_frame_path=eph_path,
                    )
            except Exception as exc:
                total_agy_ms += int(round((time.perf_counter() - t_agy) * 1000))
                ok = False
                last_error = redact_sensitive_text(str(exc))
                steps_done = max(steps_done, step_idx)
                break
            finally:
                if eph_path is not None:
                    try:
                        if eph_path.exists():
                            eph_path.unlink()
                    except OSError:
                        pass

            total_agy_ms += int(round((time.perf_counter() - t_agy) * 1000))
            steps_done = step_idx
            last_spoken = step.spoken_response

            if expected_revision is not None and self.control.revision != expected_revision:
                ok = False
                last_error = "Cancelled stale action batch due to newer user steering revision."
                break

            actions = list(step.actions)
            if actions and is_read_only_query(cmd):
                actions = [a for a in actions if a.type in _READ_ONLY_ACTION_TYPES]
            if not actions:
                break

            res = self._run_actions(actions)
            total_act_ms += int(res.get("elapsed_ms", 0))
            step_exec = [str(x) for x in res.get("executed", [])]
            if step_exec:
                all_executed.extend(step_exec)
                self.history.extend(step_exec)
            prev_window = cur_active
            prev_marks = list(cur_marks)
            last_action_result = "; ".join(step_exec) if step_exec else str(res.get("reason") or res.get("error") or "")
            if res.get("blocked_high_risk"):
                ok = False
                blocked_high_risk = True
                last_error = redact_sensitive_text(str(res.get("reason") or res.get("error", "")))
                break
            if res.get("override_or_abort") or not res.get("ok"):
                ok = False
                last_error = redact_sensitive_text(str(res.get("reason") or res.get("error", "")))
                break
            if step.done:
                break

        return TurnResult(
            ok=ok,
            tier="tier3-antigravity",
            command=orig_cmd,
            spoken_response=last_spoken,
            executed=tuple(all_executed),
            blocked_high_risk=blocked_high_risk,
            error=last_error,
            capture_ms=total_capture_ms,
            capture_age_ms=cur_age_ms,
            from_stream=cur_from_stream,
            som_count=len(cur_marks),
            uia_ms=total_uia_ms,
            vlm_ms=total_vlm_ms,
            act_ms=total_act_ms,
            total_ms=int(round((time.perf_counter() - t_all) * 1000)),
            escalated_to_agy=True,
            escalation_reason=escalation_reason,
            agy_ms=total_agy_ms,
            agy_model=last_model,
            steps_executed=max(1, steps_done),
        )

    def _build_cloud_live_adapter(self) -> Any:
        if self.live_adapter is not None:
            return self.live_adapter
        if self.live_transport == "ws":
            from .adapters.gemini_live_ws import GeminiLiveWebSocketAdapter

            self.live_adapter = GeminiLiveWebSocketAdapter(self.config)
            return self.live_adapter
        if self.live_transport == "webrtc":
            from .adapters.gemini_live_webrtc import GeminiLiveWebRTCAdapter

            self.live_adapter = GeminiLiveWebRTCAdapter(self.config)
            return self.live_adapter
        raise ValueError(f"Cannot build cloud live adapter for transport {self.live_transport!r}.")

    def _emit_cloud_privacy_once(self) -> None:
        if self._cloud_privacy_notified:
            return
        self._cloud_privacy_notified = True
        self.audit.record("cloud_live_privacy_notice", CLOUD_LIVE_PRIVACY_WARNING)
        if self._on_privacy_notice is not None:
            try:
                self._on_privacy_notice(CLOUD_LIVE_PRIVACY_WARNING)
            except Exception:
                pass

    def _scale_live_action(
        self,
        action: DesktopAction,
        origin_x: int,
        origin_y: int,
        scale_x: float,
        scale_y: float,
    ) -> DesktopAction:
        from dataclasses import replace

        def _sx(val: int | None) -> int | None:
            return None if val is None else int(round(val * scale_x)) + int(origin_x)

        def _sy(val: int | None) -> int | None:
            return None if val is None else int(round(val * scale_y)) + int(origin_y)

        box = action.box
        if box is not None:
            box = (
                int(round(box[0] * scale_x)) + int(origin_x),
                int(round(box[1] * scale_y)) + int(origin_y),
                int(round(box[2] * scale_x)) + int(origin_x),
                int(round(box[3] * scale_y)) + int(origin_y),
            )
        return replace(
            action,
            x=_sx(action.x),
            y=_sy(action.y),
            end_x=_sx(action.end_x),
            end_y=_sy(action.end_y),
            box=box,
        )

    def _execute_cloud_live_action(
        self,
        action: DesktopAction,
        *,
        cmd: str,
        allow_live_meta: bool,
        captured_window: str,
        origin_x: int,
        origin_y: int,
        scale_x: float,
        scale_y: float,
        expected_revision: int | None,
        executed_acc: list[str],
        blocked_flag: list[bool],
        act_ms_acc: list[int],
        last_error: list[str],
    ) -> tuple[bool, str]:
        if self.control.stopped or (expected_revision is not None and self.control.revision != expected_revision):
            self._stop_live_audio()
            reason = self.control.override_reason or "Cancelled by newer command or stop."
            last_error[0] = reason
            return False, reason
        if not self.dry_run and is_escape_pressed():
            self.control.stop("Escape key pressed.")
            self._stop_live_audio()
            last_error[0] = "Escape key pressed."
            return False, "Escape key pressed."
        if is_read_only_query(cmd) and action.type not in _READ_ONLY_ACTION_TYPES:
            return False, f"Ignored mutating action '{action.type}' on read-only query."

        _ext_hwnd, cur_external_win = self._resolve_target_window(allow_live_meta)
        win_verdict = validate_target_window(action, captured_window, cur_external_win)
        if not win_verdict.valid:
            self.audit.record("target_window_mismatch", win_verdict.reason)
            last_error[0] = win_verdict.reason
            return False, win_verdict.reason

        scaled = self._scale_live_action(action, origin_x, origin_y, scale_x, scale_y)
        res = self._run_actions([scaled])
        act_ms_acc[0] += int(res.get("elapsed_ms", 0))
        step_exec = [str(x) for x in res.get("executed", [])]
        if step_exec:
            executed_acc.extend(step_exec)
            self.history.extend(step_exec)
        if res.get("blocked_high_risk"):
            blocked_flag[0] = True
            reason = redact_sensitive_text(str(res.get("reason") or res.get("error", "")))
            last_error[0] = reason
            return False, reason
        if res.get("override_or_abort") or not res.get("ok"):
            self._stop_live_audio()
            reason = redact_sensitive_text(str(res.get("reason") or res.get("error", "")))
            last_error[0] = reason
            return False, reason
        return True, "; ".join(step_exec) if step_exec else "ok"

    def execute_persistent_live_action(
        self,
        action: DesktopAction,
        *,
        command_hint: str = "",
    ) -> tuple[bool, str]:
        """Run one tool action from `PersistentGeminiLiveSession` through the full safety pipeline."""
        allow_live_meta = not (self.dry_run and not self.allow_read_only_uia_in_dry_run)
        _fg_hwnd, captured_window = self._resolve_target_window(allow_live_meta)
        img_opt, origin_x, origin_y, _diff, _cap_ms = self.frame_buffer.capture(force=False)
        scale_x = 1.0
        scale_y = 1.0
        if img_opt is not None and img_opt.size[0] > 1280:
            orig_w, orig_h = img_opt.size
            new_h = max(1, int(round(orig_h * (1280 / float(orig_w)))))
            scale_x = orig_w / 1280.0
            scale_y = orig_h / float(new_h)
        executed_acc: list[str] = []
        blocked_flag = [False]
        act_ms_acc = [0]
        last_error = [""]
        return self._execute_cloud_live_action(
            action,
            cmd=command_hint,
            allow_live_meta=allow_live_meta,
            captured_window=captured_window,
            origin_x=origin_x,
            origin_y=origin_y,
            scale_x=scale_x,
            scale_y=scale_y,
            expected_revision=None,
            executed_acc=executed_acc,
            blocked_flag=blocked_flag,
            act_ms_acc=act_ms_acc,
            last_error=last_error,
        )

    def _run_cloud_live_transport(
        self,
        cmd: str,
        *,
        allow_live_meta: bool,
        t_all: float,
        expected_revision: int | None,
    ) -> TurnResult:
        tier_name = f"tier-live-{self.live_transport}"
        self._emit_cloud_privacy_once()
        try:
            adapter = self._build_cloud_live_adapter()
        except Exception as exc:
            return TurnResult(
                ok=False,
                tier=tier_name,
                command=cmd,
                spoken_response="",
                executed=(),
                error=redact_sensitive_text(str(exc)),
                total_ms=int(round((time.perf_counter() - t_all) * 1000)),
            )

        health = adapter.health_check()
        if not health.ready:
            msg = f"{health.details} {health.action_required}".strip()
            return TurnResult(
                ok=False,
                tier=tier_name,
                command=cmd,
                spoken_response="",
                executed=(),
                error=redact_sensitive_text(msg),
                total_ms=int(round((time.perf_counter() - t_all) * 1000)),
            )

        _fg_hwnd, captured_window = self._resolve_target_window(allow_live_meta)
        img_opt, origin_x, origin_y, _diff, capture_ms = self.frame_buffer.capture(force=True)
        assert img_opt is not None
        img = img_opt
        orig_w, orig_h = img.size
        scale_x = 1.0
        scale_y = 1.0
        if orig_w > 1280:
            new_h = max(1, int(round(orig_h * (1280 / float(orig_w)))))
            img = img.resize((1280, new_h), Image.Resampling.BILINEAR)
            scale_x = orig_w / 1280.0
            scale_y = orig_h / float(new_h)

        executed_acc: list[str] = []
        blocked_flag = [False]
        act_ms_acc = [0]
        last_error = [""]

        def _exec_cb(action: DesktopAction) -> tuple[bool, str]:
            return self._execute_cloud_live_action(
                action,
                cmd=cmd,
                allow_live_meta=allow_live_meta,
                captured_window=captured_window,
                origin_x=origin_x,
                origin_y=origin_y,
                scale_x=scale_x,
                scale_y=scale_y,
                expected_revision=expected_revision,
                executed_acc=executed_acc,
                blocked_flag=blocked_flag,
                act_ms_acc=act_ms_acc,
                last_error=last_error,
            )

        def _should_abort() -> bool:
            if self.control.stopped:
                return True
            if expected_revision is not None and self.control.revision != expected_revision:
                return True
            if not self.dry_run and is_escape_pressed():
                self.control.stop("Escape key pressed.")
                return True
            return False

        try:
            step = adapter.plan_step_from_image(
                cmd,
                img,
                execute_action=_exec_cb,
                on_audio=self._play_live_audio_chunk if self.live_audio else None,
                on_interrupted=self._stop_live_audio,
                should_abort=_should_abort,
            )
        except Exception as exc:
            self._stop_live_audio()
            return TurnResult(
                ok=False,
                tier=tier_name,
                command=cmd,
                spoken_response="",
                executed=tuple(executed_acc),
                blocked_high_risk=blocked_flag[0],
                error=redact_sensitive_text(str(exc)),
                capture_ms=capture_ms,
                act_ms=act_ms_acc[0],
                total_ms=int(round((time.perf_counter() - t_all) * 1000)),
            )

        ok = not blocked_flag[0] and not last_error[0]
        return TurnResult(
            ok=ok,
            tier=tier_name,
            command=cmd,
            spoken_response=step.spoken_response,
            executed=tuple(executed_acc),
            blocked_high_risk=blocked_flag[0],
            error=last_error[0],
            capture_ms=capture_ms,
            act_ms=act_ms_acc[0],
            total_ms=int(round((time.perf_counter() - t_all) * 1000)),
        )

    def _handle_command_locked(
        self,
        raw_text: str,
        *,
        source: str = "text",
        expected_revision: int | None = None,
    ) -> TurnResult:
        t_all = time.perf_counter()
        cmd = raw_text.strip()
        if not cmd:
            return TurnResult(False, "empty", "", "Empty command.", (), error="Empty command.")
        if not self.control.wait_if_paused():
            reason = self.control.override_reason or "Stopped by user."
            return TurnResult(False, "aborted", cmd, "", (), error=reason, total_ms=int(round((time.perf_counter() - t_all) * 1000)))
        if expected_revision is not None and self.control.revision != expected_revision:
            return TurnResult(
                False,
                "aborted",
                cmd,
                "",
                (),
                error="Cancelled stale task due to newer user steering revision.",
                total_ms=int(round((time.perf_counter() - t_all) * 1000)),
            )
        if self.control.stopped:
            reason = self.control.override_reason or "Stopped by user."
            return TurnResult(False, "aborted", cmd, "", (), error=reason, total_ms=int(round((time.perf_counter() - t_all) * 1000)))
        if not self.dry_run and is_escape_pressed():
            self.control.stop("Escape key pressed.")
            return TurnResult(False, "aborted", cmd, "", (), error="Escape key pressed.", total_ms=int(round((time.perf_counter() - t_all) * 1000)))

        if self.live_transport in {"ws", "webrtc"}:
            allow_live_meta = not (self.dry_run and not self.allow_read_only_uia_in_dry_run)
            return self._run_cloud_live_transport(
                cmd,
                allow_live_meta=allow_live_meta,
                t_all=t_all,
                expected_revision=expected_revision,
            )

        route = classify_hybrid_route(cmd, self.brain_mode)
        voice_direct = bool(
            source == "voice"
            and self._voice_to_agy
            and self.agy_bridge is not None
            and self.brain_mode != "local"
        )
        direct_to_agy = bool((route.escalate or voice_direct) and self.agy_bridge is not None)
        escalation_reason = (
            route.reason
            if (route.escalate and route.reason)
            else ("voice_to_agy" if voice_direct else "")
        )
        explicit_agy_prefix = direct_to_agy and route.reason == "explicit_prefix"

        # Tier 0: Zero-VLM instant reflex (<50 ms) unless explicitly prefixed for Antigravity or Direct AGY Voice
        allow_fast_in_agy = self.brain_mode == "antigravity" and self.allow_fast_reflexes_in_agy and not explicit_agy_prefix
        if (
            not explicit_agy_prefix
            and not voice_direct
            and (
                allow_fast_in_agy
                or not (self.brain_mode == "antigravity" and self.agy_bridge is not None)
            )
        ):
            reflex = parse_instant_command(cmd)
            if reflex is not None:
                res = self._run_actions([reflex])
                executed = tuple(str(x) for x in res.get("executed", []))
                if executed:
                    self.history.extend(executed)
                return TurnResult(
                    ok=bool(res.get("ok")),
                    tier="tier0-reflex",
                    command=cmd,
                    spoken_response=f"Done: {reflex.label or reflex.type}.",
                    executed=executed,
                    blocked_high_risk=bool(res.get("blocked_high_risk", False)),
                    error=redact_sensitive_text(str(res.get("reason") or res.get("error", ""))),
                    act_ms=int(res.get("elapsed_ms", 0)),
                    total_ms=int(round((time.perf_counter() - t_all) * 1000)),
                )

        allow_live_meta = not (self.dry_run and not self.allow_read_only_uia_in_dry_run)
        fg_hwnd, active_win = self._resolve_target_window(allow_live_meta)

        # Tier 1: Direct UI Automation click (<150 ms, 0 screenshots, 0 VLM) unless routed directly to Tier 3
        uia_ms = 0
        if not direct_to_agy or allow_fast_in_agy:
            uia_hit, uia_ms = self._try_direct_uia_click(cmd, active_win, hwnd=fg_hwnd or None)
            if uia_hit is not None:
                if uia_hit.executed:
                    self.history.extend(uia_hit.executed)
                return TurnResult(
                    ok=uia_hit.ok,
                    tier=uia_hit.tier,
                    command=uia_hit.command,
                    spoken_response=uia_hit.spoken_response,
                    executed=uia_hit.executed,
                    blocked_high_risk=uia_hit.blocked_high_risk,
                    error=uia_hit.error,
                    uia_ms=uia_ms,
                    act_ms=uia_hit.act_ms,
                    total_ms=int(round((time.perf_counter() - t_all) * 1000)),
                )

        # Capture/reuse zero-disk RAM frame + smart active-window crop + Set-of-Marks
        (
            img,
            origin_x,
            origin_y,
            scale_x,
            scale_y,
            capture_ms,
            capture_age_ms,
            from_stream,
            marks,
            more_uia_ms,
            _fg,
            active_win,
        ) = self._capture_ram_context(
            route.cleaned_command if direct_to_agy else cmd,
            allow_live_meta,
            initial_fg_hwnd=fg_hwnd,
            initial_active_win=active_win,
        )
        uia_ms += more_uia_ms

        # Tier 3 direct escalation (`agy ...`, `plan ...`, voice_to_agy, multi-step/complex, or brain_mode="antigravity")
        if direct_to_agy and self.agy_bridge is not None:
            return self._run_tier3_antigravity(
                route.cleaned_command,
                orig_cmd=cmd,
                allow_live_meta=allow_live_meta,
                img=img,
                origin_x=origin_x,
                origin_y=origin_y,
                scale_x=scale_x,
                scale_y=scale_y,
                capture_ms=capture_ms,
                capture_age_ms=capture_age_ms,
                from_stream=from_stream,
                marks=marks,
                uia_ms=uia_ms,
                active_win=active_win,
                escalation_reason=escalation_reason,
                t_all=t_all,
                expected_revision=expected_revision,
            )

        # Tier 2: Local RTX GPU VLM (`qwen3-vl:2b`, zero disk PNGs, $0)
        t_vlm = time.perf_counter()
        try:
            step = self.adapter.plan_step_from_image(
                cmd,
                img,
                active_window=active_win,
                origin_x=origin_x,
                origin_y=origin_y,
                scale_x=scale_x,
                scale_y=scale_y,
                marks=marks,
                history=self.history,
                max_width=self.max_vlm_width,
            )
        except Exception as exc:
            vlm_ms = int(round((time.perf_counter() - t_vlm) * 1000))
            if (
                self.brain_mode == "hybrid"
                and self.agy_bridge is not None
                and isinstance(exc, ValueError)
                and not isinstance(exc, ModelUnavailableError)
                and not self.control.stopped
                and (self.dry_run or not is_escape_pressed())
            ):
                return self._run_tier3_antigravity(
                    cmd,
                    orig_cmd=cmd,
                    allow_live_meta=allow_live_meta,
                    img=img,
                    origin_x=origin_x,
                    origin_y=origin_y,
                    scale_x=scale_x,
                    scale_y=scale_y,
                    capture_ms=capture_ms,
                    capture_age_ms=capture_age_ms,
                    from_stream=from_stream,
                    marks=marks,
                    uia_ms=uia_ms,
                    active_win=active_win,
                    escalation_reason="local_vlm_fallback",
                    t_all=t_all,
                    prior_vlm_ms=vlm_ms,
                    expected_revision=expected_revision,
                )
            return TurnResult(
                ok=False,
                tier="tier2-local-vlm",
                command=cmd,
                spoken_response="",
                executed=(),
                error=redact_sensitive_text(str(exc)),
                capture_ms=capture_ms,
                capture_age_ms=capture_age_ms,
                from_stream=from_stream,
                som_count=len(marks),
                uia_ms=uia_ms,
                vlm_ms=vlm_ms,
                total_ms=int(round((time.perf_counter() - t_all) * 1000)),
            )
        vlm_ms = int(round((time.perf_counter() - t_vlm) * 1000))

        actions = list(step.actions)
        if actions and is_read_only_query(cmd):
            # Guard against small VLMs hallucinating type_text/click on pure description queries.
            actions = [a for a in actions if a.type in _READ_ONLY_ACTION_TYPES]
        if not actions:
            if (
                self.brain_mode == "hybrid"
                and self.agy_bridge is not None
                and not is_read_only_query(cmd)
                and not self.control.stopped
                and (self.dry_run or not is_escape_pressed())
            ):
                return self._run_tier3_antigravity(
                    cmd,
                    orig_cmd=cmd,
                    allow_live_meta=allow_live_meta,
                    img=img,
                    origin_x=origin_x,
                    origin_y=origin_y,
                    scale_x=scale_x,
                    scale_y=scale_y,
                    capture_ms=capture_ms,
                    capture_age_ms=capture_age_ms,
                    from_stream=from_stream,
                    marks=marks,
                    uia_ms=uia_ms,
                    active_win=active_win,
                    escalation_reason="local_vlm_fallback",
                    t_all=t_all,
                    prior_vlm_ms=vlm_ms,
                    local_caption=step.spoken_response or step.status_summary or "",
                    expected_revision=expected_revision,
                )
            return TurnResult(
                ok=True,
                tier="tier2-local-vlm",
                command=cmd,
                spoken_response=step.spoken_response,
                executed=(),
                capture_ms=capture_ms,
                capture_age_ms=capture_age_ms,
                from_stream=from_stream,
                som_count=len(marks),
                uia_ms=uia_ms,
                vlm_ms=vlm_ms,
                total_ms=int(round((time.perf_counter() - t_all) * 1000)),
            )

        if expected_revision is not None and self.control.revision != expected_revision:
            return TurnResult(
                ok=False,
                tier="aborted",
                command=cmd,
                spoken_response="",
                executed=(),
                error="Cancelled stale action batch due to newer user steering revision.",
                total_ms=int(round((time.perf_counter() - t_all) * 1000)),
            )

        res = self._run_actions(actions)
        executed = tuple(str(x) for x in res.get("executed", []))
        if executed:
            self.history.extend(executed)
        return TurnResult(
            ok=bool(res.get("ok")),
            tier="tier2-local-vlm",
            command=cmd,
            spoken_response=step.spoken_response,
            executed=executed,
            blocked_high_risk=bool(res.get("blocked_high_risk", False)),
            error=redact_sensitive_text(str(res.get("reason") or res.get("error", ""))),
            capture_ms=capture_ms,
            capture_age_ms=capture_age_ms,
            from_stream=from_stream,
            som_count=len(marks),
            uia_ms=uia_ms,
            vlm_ms=vlm_ms,
            act_ms=int(res.get("elapsed_ms", 0)),
            total_ms=int(round((time.perf_counter() - t_all) * 1000)),
        )
