"""Skydive-inspired floating rounded-pill HUD with Win11 polish, NoticePill, and OverlayProxy."""

from __future__ import annotations

import ctypes
import queue
import sys
import threading
import time
import tkinter as tk
from ctypes import wintypes
from typing import Callable

from ..screen import ensure_dpi_aware, get_screen_size, get_virtual_screen_bounds
from .pointer_overlay import PointerOverlay

HUD_WINDOW_TITLE = "Skydive-AGY Assistant"
DEFAULT_VOICE_LABEL = "Local Offline Voice (not native Antigravity voice)"
CLOUD_LIVE_WS_BADGE = "Cloud Live WS (Free/Paid API Key)"
CLOUD_LIVE_WEBRTC_BADGE = "Cloud Live WebRTC (Free/Paid API Key)"
CLOUD_LIVE_PRIVACY_WARNING = (
    "Privacy Warning: Unpaid/Free Tier GEMINI_API_KEY streams may be reviewed by humans "
    "to improve Google products — do NOT stream passwords, banking tabs, API keys, or private IDs."
)

BG_PILL = "#121418"
BORDER_PILL = "#262A34"
BG_NOTICE = "#121418"
BG_SAFETY = "#2C191E"
BG_CHIP = "#1D2028"
BG_HEADER = "#15171D"
COLOR_TEXT = "#F2F4F8"
COLOR_MUTED = "#8A919E"
COLOR_ACCENT = "#4E9BFF"
COLOR_WARM = "#5EEAD4"
COLOR_WARN = "#FBBF24"
COLOR_DANGER = "#FF8487"
COLOR_BTN = "#23262E"
COLOR_BTN_HOVER = "#2F3440"
COLOR_BTN_ACTIVE = "#3C4252"
COLOR_END = "#D94442"
COLOR_END_HOVER = "#E85452"
COLOR_ALLOW = "#92C7F9"
COLOR_ALLOW_TEXT = "#102436"

# Win32 constants for WS_EX_NOACTIVATE, DWM Win11 polish, and Ctrl+Alt+Space hotkey
GWL_EXSTYLE = -20
GA_ROOT = 2
HWND_TOPMOST = -1
SWP_NOSIZE = 0x0001
SWP_NOMOVE = 0x0002
SWP_NOACTIVATE = 0x0010
SWP_FRAMECHANGED = 0x0020
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_NOACTIVATE = 0x08000000

DWMWA_USE_IMMERSIVE_DARK_MODE = 20
DWMWA_WINDOW_CORNER_PREFERENCE = 33
DWMWA_SYSTEMBACKDROP_TYPE = 38
DWMWCP_ROUND = 2
DWMSBT_TRANSIENTWINDOW = 3

MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
VK_SPACE = 0x20
WM_HOTKEY = 0x0312
PM_REMOVE = 0x0001
HOTKEY_ID_COMPOSER = 1

_TIER_LABELS: dict[str, str] = {
    "tier0-reflex": "T0 Reflex",
    "tier1-uia": "T1 UIA",
    "tier2-local-vlm": "T2 RTX Qwen",
    "tier3-antigravity": "T3 Antigravity",
    "tier-live-ws": "Cloud Live WS",
    "tier-live-webrtc": "Cloud Live WebRTC",
    "empty": "Idle",
    "aborted": "Stopped",
}

_CLOUD_LIVE_BADGES: dict[str, str] = {
    "ws": CLOUD_LIVE_WS_BADGE,
    "webrtc": CLOUD_LIVE_WEBRTC_BADGE,
}

_BRAIN_MODE_ORDER: tuple[str, ...] = ("hybrid", "local", "antigravity")
_BRAIN_MODE_LABELS: dict[str, str] = {
    "hybrid": "Hybrid",
    "local": "Local $0",
    "antigravity": "AGY",
}

_LIVE_TRANSPORT_ORDER: tuple[str, ...] = ("local", "ws", "webrtc")
_LIVE_TRANSPORT_LABELS: dict[str, str] = {
    "local": "Local",
    "ws": "Live WS",
    "webrtc": "Live Duplex",
}


def _apply_win11_dwm(hwnd: int) -> None:
    """Apply rounded corners, dark mode, and subtle Acrylic backdrop where supported."""
    if sys.platform != "win32" or not hwnd:
        return
    try:
        dwmapi = ctypes.windll.dwmapi
        dwmapi.DwmSetWindowAttribute.argtypes = [
            wintypes.HWND,
            wintypes.DWORD,
            ctypes.c_void_p,
            wintypes.DWORD,
        ]
        dwmapi.DwmSetWindowAttribute.restype = ctypes.c_long
        for attr, val in (
            (DWMWA_USE_IMMERSIVE_DARK_MODE, 1),
            (DWMWA_WINDOW_CORNER_PREFERENCE, DWMWCP_ROUND),
            (DWMWA_SYSTEMBACKDROP_TYPE, DWMSBT_TRANSIENTWINDOW),
        ):
            try:
                cval = ctypes.c_int(val)
                dwmapi.DwmSetWindowAttribute(
                    wintypes.HWND(hwnd),
                    wintypes.DWORD(attr),
                    ctypes.byref(cval),
                    ctypes.sizeof(cval),
                )
            except Exception:
                pass
    except Exception:
        pass


def _is_hud_window_title(title: str | None) -> bool:
    return (title or "").strip().lower().startswith(HUD_WINDOW_TITLE.lower())


class OverlayProxy:
    """Thread-safe proxy marshaling overlay calls to FloatingHUD._events (Tk main thread)."""

    def __init__(self, hud: FloatingHUD) -> None:
        self._hud = hud

    def show_agent_cursor(self, x: int, y: int, label: str = "", duration_ms: int = 1600) -> None:
        self._hud._events.put(("overlay_agent_cursor", (int(x), int(y), str(label), int(duration_ms))))

    def pulse_click(self, x: int, y: int) -> None:
        self._hud._events.put(("overlay_pulse_click", (int(x), int(y))))

    def show_pointer(self, x: int, y: int, label: str = "", duration_ms: int = 2200) -> None:
        self._hud._events.put(("overlay_pointer", (int(x), int(y), str(label), int(duration_ms))))

    def show_box(
        self,
        box: tuple[int, int, int, int],
        label: str = "",
        risk: bool = False,
        duration_ms: int = 2800,
    ) -> None:
        self._hud._events.put(("overlay_box", (box, str(label), bool(risk), int(duration_ms))))

    def show_arrow(
        self, x1: int, y1: int, x2: int, y2: int, label: str = "", duration_ms: int = 2400
    ) -> None:
        self._hud._events.put(
            ("overlay_arrow", (int(x1), int(y1), int(x2), int(y2), str(label), int(duration_ms)))
        )

    def show_paused_cursor(self, x: int, y: int, label: str = "Paused") -> None:
        self._hud._events.put(("overlay_paused_cursor", (int(x), int(y), str(label))))

    def clear(self) -> None:
        self._hud._events.put(("clear_overlay", None))


class FloatingHUD:
    """Floating composer bar + NoticePill modeled on Skydive.xaml and NoticePill.xaml."""

    def __init__(
        self,
        on_submit: Callable[[str], None],
        on_mic: Callable[[], None],
        on_pause_toggle: Callable[[], None],
        on_stop: Callable[[], None],
        voice_label: str = DEFAULT_VOICE_LABEL,
        mode_summary: str = "",
        on_quit: Callable[[], None] | None = None,
        on_profile_cycle: Callable[[], tuple[str, str]] | None = None,
        profile_label: str = "Balanced",
        on_live_dictate_toggle: Callable[[], bool] | None = None,
        withdraw: bool = False,
        on_brain_mode_cycle: Callable[[], str] | None = None,
        brain_mode: str = "hybrid",
        on_voice_to_agy_toggle: Callable[[], bool] | None = None,
        voice_to_agy: bool = False,
        initial_agy_status: str = "AGY Idle",
        register_hotkey: bool = True,
        live_transport: str = "local",
        on_live_transport_cycle: Callable[[], str] | None = None,
    ) -> None:
        self._on_submit = on_submit
        self._on_mic = on_mic
        self._on_pause_toggle = on_pause_toggle
        self._on_stop = on_stop
        self._on_quit = on_quit
        self._on_profile_cycle = on_profile_cycle
        self._on_live_dictate_toggle = on_live_dictate_toggle
        self._on_brain_mode_cycle = on_brain_mode_cycle
        self._on_voice_to_agy_toggle = on_voice_to_agy_toggle
        self._on_live_transport_cycle = on_live_transport_cycle
        self.voice_label = voice_label
        self.mode_summary = mode_summary
        self.profile_label = profile_label
        self._brain_mode = (brain_mode or "hybrid").strip().lower()
        if self._brain_mode not in _BRAIN_MODE_LABELS:
            self._brain_mode = "hybrid"
        self._voice_to_agy = bool(voice_to_agy)
        self._initial_agy_status = initial_agy_status or "AGY Idle"
        self._live_transport = (live_transport or "local").strip().lower()
        if self._live_transport not in {"local", "ws", "webrtc"}:
            self._live_transport = "local"
        self._cloud_privacy_shown = False
        self._live_dictating = False

        self._events: queue.Queue[tuple[str, object]] = queue.Queue()
        self._drag_offset = (0, 0)
        self._wave_step = 0
        self._audio_level = 0.0
        self._audio_level_ts = 0.0
        self._audio_lock = threading.Lock()
        self._is_listening = False
        self._is_paused = False
        self._is_collapsed = False
        self._noactivate_enabled = True
        self._hotkey_registered = False

        self._confirm_lock = threading.Lock()
        self._confirm_event: threading.Event | None = None
        self._confirm_result = False
        self._confirm_resolved = True

        self._ext_lock = threading.Lock()
        self.last_external_hwnd: int = 0
        self.last_external_title: str = ""
        self._own_hwnds: set[int] = set()

        self._started_at = time.monotonic()
        self._last_timer_sec = -1

        ensure_dpi_aware()
        self.root = tk.Tk()
        self.root.title(HUD_WINDOW_TITLE)
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.root.configure(bg=BG_PILL)

        self.pointer_overlay = PointerOverlay(self.root)

        sw, sh = get_screen_size()
        width = min(680, max(580, sw - 60))
        height = 196
        self._expanded_width = width
        self._expanded_height = height
        x = max(20, (sw - width) // 2)
        y = max(40, sh - height - 20)
        self.root.geometry(f"{width}x{height}+{x}+{y}")

        self._build_ui()
        self.root.update_idletasks()
        self._refresh_own_hwnds()
        _apply_win11_dwm(self._get_root_hwnd())
        self._set_noactivate(True)
        self.poll_external_window()

        if withdraw:
            self.root.withdraw()
        elif sys.platform == "win32" and register_hotkey:
            self._register_global_hotkey()

        self._poll_job = self.root.after(16, self._process_events)

    def create_overlay_proxy(self) -> OverlayProxy:
        """Return a thread-safe proxy forwarding overlay calls to the Tk main thread."""
        return OverlayProxy(self)

    @property
    def is_confirming(self) -> bool:
        with self._confirm_lock:
            return self._confirm_event is not None and not self._confirm_resolved

    def _get_root_hwnd(self) -> int:
        if sys.platform != "win32":
            return 0
        user32 = ctypes.windll.user32
        user32.IsWindow.argtypes = [wintypes.HWND]
        user32.IsWindow.restype = wintypes.BOOL
        user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
        user32.GetAncestor.restype = wintypes.HWND
        try:
            outer = int(self.root.frame(), 16)
            if outer and user32.IsWindow(outer):
                return outer
        except Exception:
            pass
        try:
            inner = int(self.root.winfo_id())
            root_hwnd = int(user32.GetAncestor(inner, GA_ROOT) or 0)
            return root_hwnd or inner
        except Exception:
            return 0

    def _refresh_own_hwnds(self) -> None:
        hwnds: set[int] = set()
        root_hwnd = self._get_root_hwnd()
        if root_hwnd:
            hwnds.add(root_hwnd)
        try:
            inner = int(self.root.winfo_id())
            if inner:
                hwnds.add(inner)
        except Exception:
            pass
        try:
            ov_hwnd = self.pointer_overlay.get_hwnd()
            if ov_hwnd:
                hwnds.add(ov_hwnd)
        except Exception:
            pass
        self._own_hwnds = hwnds

    def _set_noactivate(self, enabled: bool) -> None:
        self._noactivate_enabled = bool(enabled)
        if sys.platform != "win32":
            return
        try:
            hwnd = self._get_root_hwnd()
            if not hwnd:
                return
            user32 = ctypes.windll.user32
            get_long = getattr(user32, "GetWindowLongPtrW", user32.GetWindowLongW)
            set_long = getattr(user32, "SetWindowLongPtrW", user32.SetWindowLongW)
            long_ptr = ctypes.c_ssize_t
            get_long.argtypes = [wintypes.HWND, ctypes.c_int]
            get_long.restype = long_ptr
            set_long.argtypes = [wintypes.HWND, ctypes.c_int, long_ptr]
            set_long.restype = long_ptr
            user32.SetWindowPos.argtypes = [
                wintypes.HWND,
                wintypes.HWND,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                wintypes.UINT,
            ]
            user32.SetWindowPos.restype = wintypes.BOOL

            style = int(get_long(hwnd, GWL_EXSTYLE))
            if enabled:
                new_style = style | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW
            else:
                new_style = (style & ~WS_EX_NOACTIVATE) | WS_EX_TOOLWINDOW
            if new_style != style:
                set_long(hwnd, GWL_EXSTYLE, new_style)
                user32.SetWindowPos(
                    hwnd,
                    HWND_TOPMOST,
                    0,
                    0,
                    0,
                    0,
                    SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_FRAMECHANGED,
                )
        except Exception:
            pass

    def _register_global_hotkey(self) -> None:
        if sys.platform != "win32":
            return
        try:
            user32 = ctypes.windll.user32
            user32.RegisterHotKey.argtypes = [
                wintypes.HWND,
                ctypes.c_int,
                wintypes.UINT,
                wintypes.UINT,
            ]
            user32.RegisterHotKey.restype = wintypes.BOOL
            ok = user32.RegisterHotKey(0, HOTKEY_ID_COMPOSER, MOD_CONTROL | MOD_ALT, VK_SPACE)
            self._hotkey_registered = bool(ok)
        except Exception:
            self._hotkey_registered = False

    def _unregister_global_hotkey(self) -> None:
        if sys.platform != "win32" or not self._hotkey_registered:
            return
        try:
            user32 = ctypes.windll.user32
            user32.UnregisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int]
            user32.UnregisterHotKey.restype = wintypes.BOOL
            user32.UnregisterHotKey(0, HOTKEY_ID_COMPOSER)
        except Exception:
            pass
        self._hotkey_registered = False

    def _poll_hotkey(self) -> None:
        if sys.platform != "win32" or not self._hotkey_registered:
            return
        try:
            user32 = ctypes.windll.user32
            user32.PeekMessageW.argtypes = [
                ctypes.POINTER(wintypes.MSG),
                wintypes.HWND,
                wintypes.UINT,
                wintypes.UINT,
                wintypes.UINT,
            ]
            user32.PeekMessageW.restype = wintypes.BOOL
            msg = wintypes.MSG()
            while user32.PeekMessageW(ctypes.byref(msg), 0, WM_HOTKEY, WM_HOTKEY, PM_REMOVE):
                if int(msg.wParam) == HOTKEY_ID_COMPOSER:
                    self._activate_composer()
        except Exception:
            pass

    def poll_external_window(self) -> tuple[int, str]:
        """Record the active foreground window when it is not Skydive HUD/Overlay."""
        if sys.platform != "win32":
            return self.get_last_external_window()
        try:
            user32 = ctypes.windll.user32
            user32.GetForegroundWindow.restype = wintypes.HWND
            hwnd = int(user32.GetForegroundWindow() or 0)
            if not hwnd or hwnd in self._own_hwnds:
                return self.get_last_external_window()
            user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
            user32.GetWindowTextLengthW.restype = ctypes.c_int
            user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
            user32.GetWindowTextW.restype = ctypes.c_int
            length = int(user32.GetWindowTextLengthW(hwnd))
            if length <= 0:
                return self.get_last_external_window()
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            title = buf.value.strip()
            if not title or _is_hud_window_title(title):
                return self.get_last_external_window()
            with self._ext_lock:
                self.last_external_hwnd = hwnd
                self.last_external_title = title
                return hwnd, title
        except Exception:
            return self.get_last_external_window()

    def get_last_external_window(self) -> tuple[int, str]:
        """Thread-safe accessor returning `(hwnd, title)` of the user's real foreground app."""
        with self._ext_lock:
            return self.last_external_hwnd, self.last_external_title

    def _activate_composer(self, _event: tk.Event | None = None) -> None:
        self.poll_external_window()
        if self._is_collapsed:
            self.toggle_collapse()
        self._set_noactivate(False)
        if sys.platform == "win32":
            try:
                hwnd = self._get_root_hwnd()
                if hwnd:
                    user32 = ctypes.windll.user32
                    user32.SetForegroundWindow.argtypes = [wintypes.HWND]
                    user32.SetForegroundWindow.restype = wintypes.BOOL
                    user32.SetForegroundWindow(hwnd)
            except Exception:
                pass
        try:
            self.entry.focus_force()
        except tk.TclError:
            pass

    def _deactivate_composer(self, restore_external: bool = True) -> None:
        self._set_noactivate(True)
        try:
            if self.root.focus_get() is self.entry:
                self.root.focus_set()
        except Exception:
            pass
        if restore_external and sys.platform == "win32":
            ext_hwnd, _ = self.get_last_external_window()
            if ext_hwnd and ext_hwnd not in self._own_hwnds:
                try:
                    user32 = ctypes.windll.user32
                    user32.IsWindow.argtypes = [wintypes.HWND]
                    user32.IsWindow.restype = wintypes.BOOL
                    user32.SetForegroundWindow.argtypes = [wintypes.HWND]
                    user32.SetForegroundWindow.restype = wintypes.BOOL
                    if user32.IsWindow(ext_hwnd):
                        user32.SetForegroundWindow(ext_hwnd)
                except Exception:
                    pass

    def _bind_hover(self, widget: tk.Button, normal_bg: str | Callable[[], str], hover_bg: str) -> None:
        def _resolve_normal() -> str:
            return normal_bg() if callable(normal_bg) else normal_bg

        def _on_enter(_e: tk.Event) -> None:
            try:
                widget.configure(bg=hover_bg)
            except tk.TclError:
                pass

        def _on_leave(_e: tk.Event) -> None:
            try:
                widget.configure(bg=_resolve_normal())
            except tk.TclError:
                pass

        widget.bind("<Enter>", _on_enter, add="+")
        widget.bind("<Leave>", _on_leave, add="+")

    def _draw_ambient_glow(self) -> None:
        if not hasattr(self, "glow_canvas"):
            return
        c = self.glow_canvas
        c.delete("all")
        w = max(self._expanded_width, c.winfo_width() or self._expanded_width)
        h = max(36, c.winfo_height() or 36)
        # Smooth deep-blue ambient bottom glow inspired by Antigravity's voice HUD card
        bands = (
            "#121418", "#12151A", "#11161D", "#111720", "#101924",
            "#101B29", "#0F1E2F", "#0F2135", "#0E253C", "#0E2944",
            "#0D2D4C", "#0D3255", "#0E375E", "#0E3C66",
        )
        n = len(bands)
        step = h / float(n)
        for i, col in enumerate(bands):
            y0 = int(i * step)
            y1 = int((i + 1) * step) + 1
            c.create_rectangle(0, y0, w, y1, fill=col, outline="")

    def _build_ui(self) -> None:
        # Outer dark matte card frame with subtle hairline border
        self.card_frame = tk.Frame(
            self.root,
            bg=BG_PILL,
            highlightbackground=BORDER_PILL,
            highlightthickness=1,
        )
        self.card_frame.pack(fill="both", expand=True)

        # ── Top Header Bar (Waveform · Title · Timer  |  Mic · Brain · Transport · − · | · ×) ──
        self.header_frame = tk.Frame(self.card_frame, bg=BG_HEADER, padx=12, pady=7)
        self.header_frame.pack(fill="x")
        self.header_frame.bind("<ButtonPress-1>", self._start_drag)
        self.header_frame.bind("<B1-Motion>", self._on_drag)

        # Left cluster: animated blue waveform + bold title + elapsed session timer
        self.header_left = tk.Frame(self.header_frame, bg=BG_HEADER)
        self.header_left.pack(side="left")
        self.header_left.bind("<ButtonPress-1>", self._start_drag)
        self.header_left.bind("<B1-Motion>", self._on_drag)

        self.voice_orb_canvas = tk.Canvas(self.header_left, width=18, height=18, bg=BG_HEADER, highlightthickness=0)
        self.voice_orb_canvas.pack(side="left", padx=(0, 3))
        self._voice_orb_ring = self.voice_orb_canvas.create_oval(2, 2, 16, 16, outline="#262A34", width=1.2)
        self._voice_orb_core = self.voice_orb_canvas.create_oval(6, 6, 12, 12, fill=COLOR_ACCENT, outline="")
        self.voice_orb_canvas.bind("<ButtonPress-1>", self._start_drag)
        self.voice_orb_canvas.bind("<B1-Motion>", self._on_drag)

        self.wave_canvas = tk.Canvas(self.header_left, width=22, height=18, bg=BG_HEADER, highlightthickness=0)
        self.wave_canvas.pack(side="left", padx=(0, 7))
        self._wave_bars = [
            self.wave_canvas.create_line(3 + i * 5, 9, 3 + i * 5, 9, fill=COLOR_ACCENT, width=2, capstyle="round")
            for i in range(4)
        ]

        self.title_label = tk.Label(
            self.header_left,
            text="Skydive",
            bg=BG_HEADER,
            fg=COLOR_TEXT,
            font=("Segoe UI", 10, "bold"),
        )
        self.title_label.pack(side="left", padx=(0, 7))
        self.title_label.bind("<ButtonPress-1>", self._start_drag)
        self.title_label.bind("<B1-Motion>", self._on_drag)

        self.timer_label = tk.Label(
            self.header_left,
            text="0:00",
            bg=BG_HEADER,
            fg=COLOR_MUTED,
            font=("Segoe UI", 9),
        )
        self.timer_label.pack(side="left")
        self.timer_label.bind("<ButtonPress-1>", self._start_drag)
        self.timer_label.bind("<B1-Motion>", self._on_drag)

        # Right cluster: sleek pill controls + divider + red × End button
        self.win_controls = tk.Frame(self.header_frame, bg=BG_HEADER)
        self.win_controls.pack(side="right")

        self.mic_btn = tk.Button(
            self.win_controls,
            text="Mic",
            bg=COLOR_BTN,
            fg=COLOR_TEXT,
            activebackground=COLOR_BTN_ACTIVE,
            activeforeground=COLOR_TEXT,
            relief="flat",
            font=("Segoe UI", 8, "bold"),
            padx=8,
            pady=3,
            cursor="hand2",
            takefocus=0,
            command=self._on_mic,
        )
        self.mic_btn.pack(side="left", padx=(0, 4))
        self._bind_hover(
            self.mic_btn,
            lambda: "#1E4B7A" if self._is_listening else COLOR_BTN,
            COLOR_BTN_HOVER,
        )

        self.brain_btn = tk.Button(
            self.win_controls,
            text=_BRAIN_MODE_LABELS.get(self._brain_mode, "Hybrid"),
            bg=COLOR_BTN,
            fg=COLOR_ACCENT,
            activebackground=COLOR_BTN_ACTIVE,
            activeforeground=COLOR_TEXT,
            relief="flat",
            font=("Segoe UI", 8, "bold"),
            padx=8,
            pady=3,
            cursor="hand2",
            takefocus=0,
            command=self._handle_brain_mode_cycle,
        )
        self.brain_btn.pack(side="left", padx=(0, 4))
        self._bind_hover(self.brain_btn, COLOR_BTN, COLOR_BTN_HOVER)

        is_cloud_live = self._live_transport in {"ws", "webrtc"}
        self.transport_btn = tk.Button(
            self.win_controls,
            text=_LIVE_TRANSPORT_LABELS.get(self._live_transport, "Local"),
            bg="#4A3516" if is_cloud_live else COLOR_BTN,
            fg=COLOR_WARN if is_cloud_live else COLOR_TEXT,
            activebackground=COLOR_BTN_ACTIVE,
            activeforeground=COLOR_TEXT,
            relief="flat",
            font=("Segoe UI", 8, "bold"),
            padx=8,
            pady=3,
            cursor="hand2",
            takefocus=0,
            command=self._handle_live_transport_cycle,
        )
        if self._on_live_transport_cycle is not None or self._live_transport != "local":
            self.transport_btn.pack(side="left", padx=(0, 4))
        self._bind_hover(
            self.transport_btn,
            lambda: "#4A3516" if self._live_transport in {"ws", "webrtc"} else COLOR_BTN,
            COLOR_BTN_HOVER,
        )

        self.voice_agy_btn = tk.Button(
            self.win_controls,
            text="Direct AGY: ON" if self._voice_to_agy else "Direct AGY",
            bg="#1E4B7A" if self._voice_to_agy else COLOR_BTN,
            fg="#E0F4FF" if self._voice_to_agy else COLOR_TEXT,
            activebackground=COLOR_BTN_ACTIVE,
            activeforeground=COLOR_TEXT,
            relief="flat",
            font=("Segoe UI", 8, "bold"),
            padx=7,
            pady=3,
            cursor="hand2",
            takefocus=0,
            command=self._handle_voice_to_agy_toggle,
        )
        self.voice_agy_btn.pack(side="left", padx=(0, 4))
        self._bind_hover(
            self.voice_agy_btn,
            lambda: "#1E4B7A" if self._voice_to_agy else COLOR_BTN,
            "#2B6CB0",
        )

        self.profile_btn = tk.Button(
            self.win_controls,
            text=self.profile_label,
            bg=COLOR_BTN,
            fg=COLOR_ACCENT,
            activebackground=COLOR_BTN_ACTIVE,
            activeforeground=COLOR_TEXT,
            relief="flat",
            font=("Segoe UI", 8, "bold"),
            padx=6,
            pady=3,
            takefocus=0,
            command=self._handle_profile_cycle,
        )
        if self._on_profile_cycle is not None:
            self.profile_btn.pack(side="left", padx=(0, 4))
            self._bind_hover(self.profile_btn, COLOR_BTN, COLOR_BTN_HOVER)

        self.collapse_btn = tk.Button(
            self.win_controls,
            text="−",
            bg=BG_HEADER,
            fg=COLOR_MUTED,
            activebackground=COLOR_BTN_ACTIVE,
            activeforeground=COLOR_TEXT,
            relief="flat",
            font=("Segoe UI", 9, "bold"),
            padx=6,
            pady=2,
            cursor="hand2",
            takefocus=0,
            command=self.toggle_collapse,
        )
        self.collapse_btn.pack(side="left", padx=(0, 4))
        self._bind_hover(self.collapse_btn, BG_HEADER, COLOR_BTN_HOVER)

        # Subtle vertical divider before red End pill
        self.header_sep = tk.Frame(self.win_controls, bg="#2A2E39", width=1, height=18)
        self.header_sep.pack(side="left", padx=(2, 8))

        self.quit_btn = tk.Button(
            self.win_controls,
            text="×",
            bg=COLOR_END,
            fg="#FFFFFF",
            activebackground=COLOR_END_HOVER,
            activeforeground="#FFFFFF",
            relief="flat",
            font=("Segoe UI", 9, "bold"),
            padx=12,
            pady=2,
            cursor="hand2",
            takefocus=0,
            command=lambda: self._on_quit() if self._on_quit else self.close(),
        )
        self.quit_btn.pack(side="left")
        self._bind_hover(self.quit_btn, COLOR_END, COLOR_END_HOVER)

        # Subtle hairline divider separating header from open live caption body
        self.header_divider = tk.Frame(self.card_frame, bg="#222630", height=1)
        self.header_divider.pack(fill="x")

        # ── Open Body / Notice Area (clean dark canvas like Antigravity "Thinking •••") ──
        self.notice_frame = tk.Frame(self.card_frame, bg=BG_NOTICE, padx=14, pady=8)
        self.notice_frame.pack(fill="both", expand=True)
        self.notice_frame.bind("<ButtonPress-1>", self._start_drag)
        self.notice_frame.bind("<B1-Motion>", self._on_drag)

        self.notice_top = tk.Frame(self.notice_frame, bg=BG_NOTICE)
        self.notice_top.pack(fill="x")
        self.notice_top.bind("<ButtonPress-1>", self._start_drag)
        self.notice_top.bind("<B1-Motion>", self._on_drag)

        self.confirm_frame = tk.Frame(self.notice_top, bg=BG_NOTICE)
        self.allow_btn = tk.Button(
            self.confirm_frame,
            text="Allow",
            bg=COLOR_ALLOW,
            fg=COLOR_ALLOW_TEXT,
            relief="flat",
            font=("Segoe UI", 8, "bold"),
            padx=10,
            pady=2,
            takefocus=0,
            command=lambda: self._resolve_confirm(True),
        )
        self.deny_btn = tk.Button(
            self.confirm_frame,
            text="Deny",
            bg=COLOR_BTN,
            fg=COLOR_DANGER,
            relief="flat",
            font=("Segoe UI", 8, "bold"),
            padx=10,
            pady=2,
            takefocus=0,
            command=lambda: self._resolve_confirm(False),
        )
        self.allow_btn.pack(side="left", padx=(6, 4))
        self.deny_btn.pack(side="left")
        self._bind_hover(self.allow_btn, COLOR_ALLOW, "#B5DAFC")
        self._bind_hover(self.deny_btn, COLOR_BTN, COLOR_BTN_HOVER)

        self.notice_text = tk.Label(
            self.notice_top,
            text=f"Listening  •  {self.voice_label}",
            bg=BG_NOTICE,
            fg="#B7BECB",
            font=("Segoe UI", 10),
            anchor="w",
            justify="left",
            wraplength=560,
        )
        self.notice_text.pack(side="left", fill="x", expand=True)
        self.notice_text.bind("<ButtonPress-1>", self._start_drag)
        self.notice_text.bind("<B1-Motion>", self._on_drag)

        # Ambient deep-blue bottom glow strip (matches uploaded Antigravity voice HUD)
        self.glow_canvas = tk.Canvas(self.card_frame, height=28, bg="#0E253C", highlightthickness=0, bd=0)
        self.glow_canvas.pack(fill="x")
        self.glow_canvas.bind("<Configure>", lambda _e: self._draw_ambient_glow())
        self.glow_canvas.bind("<ButtonPress-1>", self._start_drag)
        self.glow_canvas.bind("<B1-Motion>", self._on_drag)

        # ── Sleek Bottom Composer & Controls Bar (blended into blue bottom edge) ──
        self.bar = tk.Frame(self.card_frame, bg="#0E3C66", padx=10, pady=4)
        self.bar.pack(fill="x")
        self.bar.bind("<ButtonPress-1>", self._start_drag)
        self.bar.bind("<B1-Motion>", self._on_drag)

        self.entry = tk.Entry(
            self.bar,
            bg="#0A1B2E",
            fg=COLOR_TEXT,
            insertbackground=COLOR_ACCENT,
            relief="flat",
            highlightbackground="#1B436E",
            highlightthickness=1,
            font=("Segoe UI", 9),
        )
        self.entry.pack(side="left", fill="x", expand=True, ipady=3, padx=(0, 6))
        self.entry.bind("<Button-1>", self._activate_composer, add="+")
        self.entry.bind("<Return>", self._handle_submit)
        self.entry.bind("<Control-Return>", self._handle_submit)
        self.entry.bind("<Escape>", self._handle_escape_entry)
        self.entry.bind("<FocusOut>", self._handle_entry_focus_out)

        self.live_dictate_btn = tk.Button(
            self.bar,
            text="Live Dictate",
            bg="#153558",
            fg=COLOR_TEXT,
            activebackground=COLOR_BTN_ACTIVE,
            relief="flat",
            font=("Segoe UI", 8, "bold"),
            padx=6,
            pady=3,
            takefocus=0,
            command=self._handle_live_dictate_toggle,
        )
        if self._on_live_dictate_toggle is not None:
            self.live_dictate_btn.pack(side="left", padx=(0, 4))
            self._bind_hover(
                self.live_dictate_btn,
                lambda: "#1E4B7A" if self._live_dictating else "#153558",
                "#1F4D7A",
            )

        self.pause_btn = tk.Button(
            self.bar,
            text="Pause",
            bg="#153558",
            fg=COLOR_TEXT,
            activebackground="#1F4D7A",
            activeforeground=COLOR_TEXT,
            relief="flat",
            font=("Segoe UI", 8, "bold"),
            padx=8,
            pady=3,
            cursor="hand2",
            takefocus=0,
            command=self._on_pause_toggle,
        )
        self.pause_btn.pack(side="left", padx=(0, 4))
        self._bind_hover(self.pause_btn, "#153558", "#1F4D7A")

        self.stop_btn = tk.Button(
            self.bar,
            text="Stop (Esc)",
            bg="#ECECEE",
            fg="#141820",
            activebackground="#D4D4D8",
            relief="flat",
            font=("Segoe UI", 8, "bold"),
            padx=8,
            pady=3,
            cursor="hand2",
            takefocus=0,
            command=self._on_stop,
        )
        self.stop_btn.pack(side="left")
        self._bind_hover(self.stop_btn, "#ECECEE", "#D4D4D8")

        # ── Slim Footer Telemetry Strip (tier · latency · AGY status · cloud badge) ──
        self.subtitle_bar = tk.Frame(self.card_frame, bg="#0E3C66", padx=10, pady=3)
        self.subtitle_bar.pack(fill="x")

        self.status_pills = tk.Frame(self.subtitle_bar, bg="#0E3C66")
        self.status_pills.pack(side="left")

        self.tier_pill = tk.Label(
            self.status_pills,
            text="Ready",
            bg="#143D66",
            fg="#87CEFF",
            font=("Segoe UI", 7, "bold"),
            padx=5,
            pady=1,
        )
        self.tier_pill.pack(side="left", padx=(0, 4))

        self.latency_label = tk.Label(
            self.status_pills,
            text="—",
            bg="#143D66",
            fg="#BFD9F2",
            font=("Segoe UI", 7),
            padx=5,
            pady=1,
        )
        self.latency_label.pack(side="left", padx=(0, 4))

        self.agy_status_label = tk.Label(
            self.status_pills,
            text=self._initial_agy_status,
            bg="#143D66",
            fg=COLOR_WARN if "warm" in self._initial_agy_status.lower() else "#BFD9F2",
            font=("Segoe UI", 7, "bold"),
            padx=5,
            pady=1,
        )
        self.agy_status_label.pack(side="left", padx=(0, 4))

        self.cloud_live_label = tk.Label(
            self.status_pills,
            text=_CLOUD_LIVE_BADGES.get(self._live_transport, ""),
            bg="#4A3516",
            fg=COLOR_WARN,
            font=("Segoe UI", 7, "bold"),
            padx=5,
            pady=1,
        )
        if self._live_transport in _CLOUD_LIVE_BADGES:
            self.cloud_live_label.pack(side="left", padx=(0, 4))

        self.esc_hint_label = tk.Label(
            self.subtitle_bar,
            text="Esc · Ctrl+Alt+Space",
            bg="#0E3C66",
            fg="#B6DAFA",
            font=("Segoe UI", 7, "bold"),
            anchor="e",
        )
        self.esc_hint_label.pack(side="right")

        sub_text = self._current_mode_summary()
        self.subtitle = tk.Label(
            self.subtitle_bar,
            text=sub_text,
            bg="#0E3C66",
            fg="#A4C8EC",
            font=("Segoe UI", 7),
            anchor="w",
        )
        self.subtitle.pack(side="left", fill="x", expand=True, padx=(4, 4))
        self.subtitle.bind("<ButtonPress-1>", self._start_drag)
        self.subtitle.bind("<B1-Motion>", self._on_drag)

        # Compact draggable Orb pill (shown only when collapsed, inspired by Skydive.xaml Blossom/Orb)
        self.orb_frame = tk.Frame(
            self.root,
            bg=BG_PILL,
            highlightbackground=COLOR_ACCENT,
            highlightthickness=1,
            padx=6,
            pady=2,
        )
        self.orb_frame.bind("<ButtonPress-1>", self._start_drag)
        self.orb_frame.bind("<B1-Motion>", self._on_drag)

        self.orb_dot = tk.Label(
            self.orb_frame,
            text="●",
            bg=BG_PILL,
            fg=COLOR_ACCENT,
            font=("Segoe UI", 9, "bold"),
            cursor="fleur",
        )
        self.orb_dot.pack(side="left", padx=(2, 4))
        self.orb_dot.bind("<ButtonPress-1>", self._start_drag)
        self.orb_dot.bind("<B1-Motion>", self._on_drag)

        self.orb_btn = tk.Button(
            self.orb_frame,
            text="Orb",
            bg=COLOR_BTN,
            fg=COLOR_TEXT,
            activebackground=COLOR_BTN_ACTIVE,
            activeforeground=COLOR_TEXT,
            relief="flat",
            font=("Segoe UI", 8, "bold"),
            padx=8,
            pady=2,
            takefocus=0,
            command=self.toggle_collapse,
        )
        self.orb_btn.pack(side="left", padx=(0, 2))
        self._bind_hover(self.orb_btn, COLOR_BTN, COLOR_BTN_HOVER)

        self.orb_close_btn = tk.Button(
            self.orb_frame,
            text="×",
            bg="#6E2B30",
            fg="#FFE5E7",
            activebackground="#A6383E",
            activeforeground="#FFFFFF",
            relief="flat",
            font=("Segoe UI", 8, "bold"),
            padx=5,
            pady=2,
            cursor="hand2",
            takefocus=0,
            command=lambda: self._on_quit() if self._on_quit else self.close(),
        )
        self.orb_close_btn.pack(side="left")
        self._bind_hover(self.orb_close_btn, "#6E2B30", "#8E3339")

    def toggle_collapse(self) -> None:
        """Collapse/expand the HUD between full bar and compact draggable Orb pill without stopping tasks."""
        x = self.root.winfo_x()
        y = self.root.winfo_y()
        if not self._is_collapsed:
            self.card_frame.pack_forget()
            self.orb_frame.pack(fill="both", expand=True, padx=4, pady=4)
            self.root.geometry(f"120x34+{x}+{y}")
            self._is_collapsed = True
        else:
            self.orb_frame.pack_forget()
            self.card_frame.pack(fill="both", expand=True)
            self.root.geometry(f"{self._expanded_width}x{self._expanded_height}+{x}+{y}")
            self._is_collapsed = False

    def _start_drag(self, event: tk.Event) -> None:
        self._drag_offset = (event.x, event.y)

    def _on_drag(self, event: tk.Event) -> None:
        bounds = get_virtual_screen_bounds()
        cur_w = max(108, self.root.winfo_width())
        cur_h = max(36, self.root.winfo_height())
        raw_x = self.root.winfo_x() + (event.x - self._drag_offset[0])
        raw_y = self.root.winfo_y() + (event.y - self._drag_offset[1])
        x = max(bounds.left, min(raw_x, bounds.right - cur_w))
        y = max(bounds.top, min(raw_y, bounds.bottom - cur_h))
        self.root.geometry(f"+{x}+{y}")

    def _handle_submit(self, _event: tk.Event | None = None) -> str:
        text = self.entry.get().strip()
        if not text:
            self._deactivate_composer(restore_external=True)
            return "break"
        self.entry.delete(0, tk.END)
        # Synchronously restore WS_EX_NOACTIVATE and foreground target BEFORE dispatching command.
        self._deactivate_composer(restore_external=True)
        self._on_submit(text)
        return "break"

    def _handle_escape_entry(self, _event: tk.Event | None = None) -> str:
        self._deactivate_composer(restore_external=True)
        self._on_stop()
        return "break"

    def _handle_entry_focus_out(self, _event: tk.Event | None = None) -> None:
        self._deactivate_composer(restore_external=False)

    def _handle_profile_cycle(self) -> None:
        if self._on_profile_cycle is None:
            return
        new_label, new_summary = self._on_profile_cycle()
        self.profile_label = new_label
        self.mode_summary = new_summary
        self.profile_btn.configure(text=new_label)
        self.subtitle.configure(text=f"{new_summary} | Voice: {self.voice_label}")
        self.set_notice(f"Profile switched to {new_label}", risk=False)

    def _handle_brain_mode_cycle(self) -> None:
        if self._on_brain_mode_cycle is not None:
            next_mode = self._on_brain_mode_cycle()
        else:
            idx = _BRAIN_MODE_ORDER.index(self._brain_mode) if self._brain_mode in _BRAIN_MODE_ORDER else 0
            next_mode = _BRAIN_MODE_ORDER[(idx + 1) % len(_BRAIN_MODE_ORDER)]
        self._apply_brain_mode_ui(next_mode)

    def _current_mode_summary(self) -> str:
        if self._on_live_transport_cycle is None:
            return self.mode_summary
        route = _LIVE_TRANSPORT_LABELS[self._live_transport]
        if self._live_transport == "local":
            route += f" / {_BRAIN_MODE_LABELS[self._brain_mode]}"
        return f"{self.mode_summary} {route}".strip()

    def _apply_brain_mode_ui(self, mode: str) -> None:
        norm = (mode or "hybrid").strip().lower()
        if norm not in _BRAIN_MODE_LABELS:
            norm = "hybrid"
        self._brain_mode = norm
        self.brain_btn.configure(text=_BRAIN_MODE_LABELS[norm])
        self.subtitle.configure(text=self._current_mode_summary())

    def _handle_voice_to_agy_toggle(self) -> None:
        if self._on_voice_to_agy_toggle is not None:
            enabled = bool(self._on_voice_to_agy_toggle())
        else:
            enabled = not self._voice_to_agy
        self._apply_voice_to_agy_ui(enabled)

    def _apply_voice_to_agy_ui(self, enabled: bool) -> None:
        self._voice_to_agy = bool(enabled)
        self.voice_agy_btn.configure(
            text="Direct AGY: ON" if self._voice_to_agy else "Direct AGY",
            bg="#1F5E78" if self._voice_to_agy else COLOR_BTN,
            fg="#E0F7FF" if self._voice_to_agy else COLOR_TEXT,
        )

    def _handle_live_dictate_toggle(self) -> None:
        if self._on_live_dictate_toggle is None:
            return
        active = bool(self._on_live_dictate_toggle())
        self._live_dictating = active
        self._is_listening = active
        self.live_dictate_btn.configure(
            text="Dictating..." if active else "Live Dictate",
            bg="#1F5E78" if active else COLOR_BTN,
        )

    def _hide_confirm_ui(self) -> None:
        try:
            self.confirm_frame.pack_forget()
            self.notice_frame.configure(bg=BG_NOTICE)
            if hasattr(self, "notice_top"):
                self.notice_top.configure(bg=BG_NOTICE)
            self.confirm_frame.configure(bg=BG_NOTICE)
            self.notice_text.configure(bg=BG_NOTICE, fg="#B7BECB")
        except tk.TclError:
            pass

    def _resolve_confirm(self, allowed: bool) -> None:
        self.resolve_pending_confirmation(allowed)
        self._hide_confirm_ui()

    def resolve_pending_confirmation(self, allowed: bool) -> bool:
        """Thread-safe immediate resolution of any pending Allow/Deny confirmation."""
        with self._confirm_lock:
            evt = self._confirm_event
            if evt is None or self._confirm_resolved:
                return False
            self._confirm_result = bool(allowed)
            self._confirm_resolved = True
            evt.set()
        self._events.put(("hide_confirm", None))
        return True

    # Thread-safe UI update API
    def set_notice(self, message: str, risk: bool = False) -> None:
        self._events.put(("notice", (message, risk)))

    def set_paused(self, paused: bool) -> None:
        self._events.put(("paused", paused))

    def set_listening(self, listening: bool) -> None:
        self._events.put(("listening", listening))

    def set_tier(self, tier: str, latency_ms: int | None = None) -> None:
        self._events.put(("tier", (str(tier or ""), latency_ms)))

    def set_agy_status(self, text: str, warm: bool = False) -> None:
        self._events.put(("agy_status", (str(text), bool(warm))))

    def set_brain_mode(self, mode: str) -> None:
        self._events.put(("brain_mode", str(mode)))

    def set_voice_to_agy(self, enabled: bool) -> None:
        self._events.put(("voice_to_agy", bool(enabled)))

    def _handle_live_transport_cycle(self) -> None:
        if self._on_live_transport_cycle is not None:
            next_transport = self._on_live_transport_cycle()
        else:
            idx = (
                _LIVE_TRANSPORT_ORDER.index(self._live_transport)
                if self._live_transport in _LIVE_TRANSPORT_ORDER
                else 0
            )
            next_transport = _LIVE_TRANSPORT_ORDER[(idx + 1) % len(_LIVE_TRANSPORT_ORDER)]
        self._apply_live_transport_ui(next_transport)
        self.maybe_show_cloud_privacy_banner(next_transport)

    def _apply_live_transport_ui(self, transport: str) -> None:
        norm = (transport or "local").strip().lower()
        if norm not in {"local", "ws", "webrtc"}:
            norm = "local"
        self._live_transport = norm
        self.subtitle.configure(text=self._current_mode_summary())
        if hasattr(self, "transport_btn"):
            is_cloud = norm in {"ws", "webrtc"}
            self.transport_btn.configure(
                text=_LIVE_TRANSPORT_LABELS.get(norm, "Local"),
                bg="#4A3516" if is_cloud else COLOR_BTN,
                fg=COLOR_WARN if is_cloud else COLOR_TEXT,
            )
        badge = _CLOUD_LIVE_BADGES.get(norm, "")
        if badge:
            self.cloud_live_label.configure(text=badge)
            if not self.cloud_live_label.winfo_manager():
                self.cloud_live_label.pack(side="left", padx=(0, 4))
        else:
            self.cloud_live_label.pack_forget()

    def set_live_transport(self, transport: str) -> None:
        """Thread-safe update of the Cloud Live WS / WebRTC honesty badge."""
        self._events.put(("live_transport", str(transport)))

    def maybe_show_cloud_privacy_banner(self, transport: str) -> bool:
        """Display the Free Tier privacy warning once on first cloud-live activation."""
        norm = (transport or "local").strip().lower()
        if norm not in _CLOUD_LIVE_BADGES or self._cloud_privacy_shown:
            return False
        self._cloud_privacy_shown = True
        self.set_notice(CLOUD_LIVE_PRIVACY_WARNING, risk=True)
        return True

    def set_audio_level(self, rms: float) -> None:
        """Thread-safe real-time mic RMS energy update for the 4-bar waveform."""
        try:
            val = max(0.0, float(rms))
        except (TypeError, ValueError):
            val = 0.0
        with self._audio_lock:
            self._audio_level = val
            self._audio_level_ts = time.monotonic()

    def show_pointer(self, x: int, y: int, label: str = "") -> None:
        self._events.put(("pointer", (x, y, label)))

    def show_paused_cursor(self, x: int, y: int, label: str = "Paused") -> None:
        self._events.put(("paused_cursor", (x, y, label)))

    def show_box(self, box: tuple[int, int, int, int], label: str = "", risk: bool = False) -> None:
        self._events.put(("box", (box, label, risk)))

    def show_arrow(self, x1: int, y1: int, x2: int, y2: int, label: str = "") -> None:
        self._events.put(("arrow", (x1, y1, x2, y2, label)))

    def clear_overlay(self) -> None:
        self._events.put(("clear_overlay", None))

    def schedule_close(self, delay_ms: int = 1200) -> None:
        """Thread-safe close scheduled on the Tkinter mainloop thread."""
        self._events.put(("schedule_close", max(0, int(delay_ms))))

    def request_confirmation(self, summary: str, reason: str, timeout_sec: int = 60) -> bool:
        """Display inline Allow/Deny banner and wait synchronously from worker thread."""
        evt = threading.Event()
        with self._confirm_lock:
            self._confirm_result = False
            self._confirm_resolved = False
            self._confirm_event = evt
        self._events.put(("confirm", f"{summary} — {reason}"))
        evt.wait(timeout=timeout_sec)
        with self._confirm_lock:
            res = self._confirm_result
            self._confirm_event = None
            self._confirm_resolved = True
        self._events.put(("hide_confirm", None))
        return res

    def _animate_wave(self) -> None:
        with self._audio_lock:
            rms = self._audio_level
            age = time.monotonic() - self._audio_level_ts
        if age > 0.35:
            rms = 0.0
        # Map RMS (~0.0005..0.06+) cleanly into [2..15] px across 4 bars.
        norm = min(1.0, max(0.0, (rms - 0.0004) / 0.045)) if rms > 0.0 else 0.0
        scales = (0.65, 1.0, 0.85, 0.55)
        for i, bar_id in enumerate(self._wave_bars):
            if self._is_listening or norm > 0.02:
                if norm > 0.02:
                    phase = scales[(self._wave_step + i) % len(scales)]
                    h = max(2, min(15, int(round(2 + norm * 13 * phase))))
                else:
                    # Subtle idle listening floor when mic is active but silent
                    h = (2, 3, 4, 2)[(self._wave_step + i) % 4]
            else:
                h = 2
            cx = 3 + i * 5
            self.wave_canvas.coords(bar_id, cx, 9 - h // 2, cx, 9 + h // 2)
        if hasattr(self, "voice_orb_canvas"):
            try:
                if self._is_listening or norm > 0.02:
                    r_core = 3.5 + norm * 2.5
                    ring_color = COLOR_WARM if norm > 0.08 else COLOR_ACCENT
                    self.voice_orb_canvas.itemconfigure(self._voice_orb_ring, outline=ring_color)
                    self.voice_orb_canvas.itemconfigure(self._voice_orb_core, fill=ring_color)
                else:
                    r_core = 3.0
                    self.voice_orb_canvas.itemconfigure(self._voice_orb_ring, outline="#262A34")
                    self.voice_orb_canvas.itemconfigure(self._voice_orb_core, fill=COLOR_MUTED)
                self.voice_orb_canvas.coords(
                    self._voice_orb_core,
                    9 - r_core,
                    9 - r_core,
                    9 + r_core,
                    9 + r_core,
                )
            except tk.TclError:
                pass
        if hasattr(self, "timer_label"):
            elapsed = int(max(0.0, time.monotonic() - self._started_at))
            if elapsed != self._last_timer_sec:
                self._last_timer_sec = elapsed
                try:
                    self.timer_label.configure(text=f"{elapsed // 60}:{elapsed % 60:02d}")
                except tk.TclError:
                    pass
        self._wave_step = (self._wave_step + 1) % 4

    def _process_events(self) -> None:
        self._poll_hotkey()
        self.poll_external_window()
        try:
            while True:
                kind, payload = self._events.get_nowait()
                if kind == "notice":
                    msg, risk = payload  # type: ignore[misc]
                    bg = BG_SAFETY if risk else BG_NOTICE
                    fg = COLOR_DANGER if risk else COLOR_TEXT
                    self.notice_frame.configure(bg=bg)
                    if hasattr(self, "notice_top"):
                        self.notice_top.configure(bg=bg)
                    self.confirm_frame.configure(bg=bg)
                    self.notice_text.configure(text=str(msg), bg=bg, fg=fg)
                elif kind == "paused":
                    self._is_paused = bool(payload)
                    self.pause_btn.configure(text="Resume" if self._is_paused else "Pause")
                elif kind == "listening":
                    self._is_listening = bool(payload)
                    self.mic_btn.configure(
                        text="Listening" if self._is_listening else "Mic",
                        bg="#1F5E78" if self._is_listening else COLOR_BTN,
                    )
                elif kind == "tier":
                    tier_key, lat_ms = payload  # type: ignore[misc]
                    label = _TIER_LABELS.get(str(tier_key), str(tier_key) or "Ready")
                    self.tier_pill.configure(text=label)
                    if lat_ms is not None:
                        ms_int = max(0, int(lat_ms))
                        lat_text = f"{ms_int} ms" if ms_int < 1000 else f"{ms_int / 1000.0:.1f} s"
                        self.latency_label.configure(text=lat_text)
                elif kind == "agy_status":
                    text, warm = payload  # type: ignore[misc]
                    self.agy_status_label.configure(
                        text=str(text),
                        fg=COLOR_WARM if warm else (COLOR_WARN if "warm" in str(text).lower() else COLOR_MUTED),
                    )
                elif kind == "brain_mode":
                    self._apply_brain_mode_ui(str(payload))
                elif kind == "voice_to_agy":
                    self._apply_voice_to_agy_ui(bool(payload))
                elif kind == "live_transport":
                    self._apply_live_transport_ui(str(payload))
                elif kind == "pointer":
                    x, y, label = payload  # type: ignore[misc]
                    self.pointer_overlay.show_pointer(int(x), int(y), str(label))
                elif kind == "paused_cursor":
                    x, y, label = payload  # type: ignore[misc]
                    self.pointer_overlay.show_paused_cursor(int(x), int(y), str(label))
                elif kind == "box":
                    box, label, risk = payload  # type: ignore[misc]
                    color = COLOR_DANGER if risk else COLOR_ACCENT
                    self.pointer_overlay.show_box(box, str(label), color=color)
                elif kind == "arrow":
                    x1, y1, x2, y2, label = payload  # type: ignore[misc]
                    self.pointer_overlay.show_arrow(int(x1), int(y1), int(x2), int(y2), str(label))
                elif kind == "overlay_agent_cursor":
                    x, y, label, duration_ms = payload  # type: ignore[misc]
                    self.pointer_overlay.show_agent_cursor(int(x), int(y), str(label), duration_ms=int(duration_ms))
                elif kind == "overlay_pulse_click":
                    x, y = payload  # type: ignore[misc]
                    self.pointer_overlay.pulse_click(int(x), int(y))
                elif kind == "overlay_pointer":
                    x, y, label, duration_ms = payload  # type: ignore[misc]
                    self.pointer_overlay.show_pointer(int(x), int(y), str(label), duration_ms=int(duration_ms))
                elif kind == "overlay_box":
                    box, label, risk, duration_ms = payload  # type: ignore[misc]
                    color = COLOR_DANGER if risk else COLOR_ACCENT
                    self.pointer_overlay.show_box(box, str(label), color=color, duration_ms=int(duration_ms))
                elif kind == "overlay_arrow":
                    x1, y1, x2, y2, label, duration_ms = payload  # type: ignore[misc]
                    self.pointer_overlay.show_arrow(
                        int(x1), int(y1), int(x2), int(y2), str(label), duration_ms=int(duration_ms)
                    )
                elif kind == "overlay_paused_cursor":
                    x, y, label = payload  # type: ignore[misc]
                    self.pointer_overlay.show_paused_cursor(int(x), int(y), str(label))
                elif kind == "clear_overlay":
                    self.pointer_overlay.clear()
                elif kind == "schedule_close":
                    self.root.after(int(payload), self.close)  # type: ignore[arg-type]
                elif kind == "hide_confirm":
                    self._hide_confirm_ui()
                elif kind == "confirm":
                    if self._is_collapsed:
                        self.toggle_collapse()
                    self.notice_frame.configure(bg=BG_SAFETY)
                    if hasattr(self, "notice_top"):
                        self.notice_top.configure(bg=BG_SAFETY)
                    self.confirm_frame.configure(bg=BG_SAFETY)
                    self.notice_text.configure(text=f"Confirm: {payload}", bg=BG_SAFETY, fg=COLOR_DANGER)
                    self.confirm_frame.pack(side="right")
        except queue.Empty:
            pass

        self._refresh_own_hwnds()
        self._animate_wave()
        self._poll_job = self.root.after(16, self._process_events)

    def run(self) -> None:
        self.root.mainloop()

    def close(self) -> None:
        self._unregister_global_hotkey()
        try:
            self.root.after_cancel(self._poll_job)
        except Exception:
            pass
        with self._confirm_lock:
            evt = self._confirm_event
            if evt is not None and not self._confirm_resolved:
                self._confirm_result = False
                self._confirm_resolved = True
                evt.set()
        self.pointer_overlay.destroy()
        try:
            self.root.destroy()
        except tk.TclError:
            pass
