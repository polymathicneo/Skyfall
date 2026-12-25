"""Native Win32 desktop actuation using ctypes SendInput and ShellExecuteW."""

from __future__ import annotations

import ctypes
import math
import os
import subprocess
import sys
import time
from ctypes import wintypes
from typing import Callable

from .safety import ExecutionControl, redact_sensitive_text
from .screen import ensure_dpi_aware, get_screen_size, get_virtual_screen_bounds

# Win32 constants
INPUT_MOUSE = 0
INPUT_KEYBOARD = 1

MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_MIDDLEDOWN = 0x0020
MOUSEEVENTF_MIDDLEUP = 0x0040
MOUSEEVENTF_WHEEL = 0x0800
MOUSEEVENTF_VIRTUALDESK = 0x4000
MOUSEEVENTF_ABSOLUTE = 0x8000

KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_UNICODE = 0x0004

VK_ESCAPE = 0x1B
_MODIFIER_VKS = frozenset({0x10, 0x11, 0x12, 0x5B})
_EXTENDED_VKS = frozenset({0x5B, 0x2E, 0x2D, 0x24, 0x23, 0x21, 0x22, 0x25, 0x26, 0x27, 0x28})

VK_MAP: dict[str, int] = {
    "ctrl": 0x11,
    "control": 0x11,
    "alt": 0x12,
    "menu": 0x12,
    "shift": 0x10,
    "win": 0x5B,
    "lwin": 0x5B,
    "enter": 0x0D,
    "return": 0x0D,
    "tab": 0x09,
    "esc": 0x1B,
    "escape": 0x1B,
    "backspace": 0x08,
    "delete": 0x2E,
    "del": 0x2E,
    "space": 0x20,
    "up": 0x26,
    "down": 0x28,
    "left": 0x25,
    "right": 0x27,
    "home": 0x24,
    "end": 0x23,
    "pageup": 0x21,
    "pgup": 0x21,
    "pagedown": 0x22,
    "pgdn": 0x22,
    "insert": 0x2D,
    "period": 0xBE,
    ".": 0xBE,
    "comma": 0xBC,
    ",": 0xBC,
    "slash": 0xBF,
    "/": 0xBF,
    "minus": 0xBD,
    "-": 0xBD,
    "equals": 0xBB,
    "=": 0xBB,
    "semicolon": 0xBA,
    ";": 0xBA,
    "quote": 0xDE,
    "'": 0xDE,
    "lbracket": 0xDB,
    "[": 0xDB,
    "rbracket": 0xDD,
    "]": 0xDD,
    "backslash": 0xDC,
    "\\": 0xDC,
    "backtick": 0xC0,
    "`": 0xC0,
}
for _i in range(1, 13):
    VK_MAP[f"f{_i}"] = 0x6F + _i
for _ch in "abcdefghijklmnopqrstuvwxyz":
    VK_MAP[_ch] = ord(_ch.upper())
for _d in "0123456789":
    VK_MAP[_d] = ord(_d)

SAFE_APP_ALIASES: dict[str, str] = {
    "notepad": "notepad.exe",
    "calculator": "calc.exe",
    "calc": "calc.exe",
    "paint": "mspaint.exe",
    "explorer": "explorer.exe",
    "file explorer": "explorer.exe",
    "edge": "msedge.exe",
    "chrome": "chrome.exe",
    "word": "winword.exe",
    "microsoft word": "winword.exe",
    "ms word": "winword.exe",
    "winword": "winword.exe",
    "new word": "winword.exe /w",
    "browser": "https://",
}

ULONG_PTR = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUTUNION(ctypes.Union):
    _fields_ = [
        ("mi", MOUSEINPUT),
        ("ki", KEYBDINPUT),
        ("hi", HARDWAREINPUT),
    ]


class INPUT(ctypes.Structure):
    _fields_ = [
        ("type", wintypes.DWORD),
        ("u", _INPUTUNION),
    ]


def is_escape_pressed() -> bool:
    """Return True if the physical Escape key is currently pressed."""
    if sys.platform != "win32":
        return False
    user32 = ctypes.windll.user32
    user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
    user32.GetAsyncKeyState.restype = ctypes.c_short
    return bool(user32.GetAsyncKeyState(VK_ESCAPE) & 0x8000)


def resolve_vk(key: str) -> int:
    """Map a normalized key name to a Windows virtual-key code."""
    normalized = key.strip().lower()
    if normalized in VK_MAP:
        return VK_MAP[normalized]
    raise ValueError(f"Unsupported key name: {key!r}")


def clamp_point(x: int, y: int, width: int, height: int) -> tuple[int, int]:
    """Clamp pixel coordinates to valid primary screen bounds."""
    cx = max(0, min(int(x), max(0, width - 1)))
    cy = max(0, min(int(y), max(0, height - 1)))
    return cx, cy


def clamp_virtual_point(x: int, y: int, left: int, top: int, width: int, height: int) -> tuple[int, int]:
    """Clamp pixel coordinates to valid multi-monitor virtual desktop bounds."""
    max_x = left + max(0, width - 1)
    max_y = top + max(0, height - 1)
    cx = max(int(left), min(int(x), int(max_x)))
    cy = max(int(top), min(int(y), int(max_y)))
    return cx, cy


class Win32InputController:
    """Performs mouse, keyboard, scroll, drag, and app-launch actions with dry-run support."""

    def __init__(
        self,
        dry_run: bool = False,
        control: ExecutionControl | None = None,
        override_threshold_px: int = 25,
        use_virtual_screen: bool = True,
        redact_logs: bool = True,
        default_glide_sec: float = 0.14,
    ) -> None:
        ensure_dpi_aware()
        self.dry_run = dry_run
        self.control = control or ExecutionControl()
        self.override_threshold_px = override_threshold_px
        self.use_virtual_screen = use_virtual_screen
        self.redact_logs = redact_logs
        self.default_glide_sec = max(0.0, float(default_glide_sec))
        self.history: list[str] = []
        self._virtual_pos: tuple[int, int] = (0, 0)
        # Optional callback(x, y) invoked on every glide step (e.g. to move the AI cursor overlay).
        self.on_move_step: Callable[[int, int], None] | None = None
        # Optional callback(x, y) invoked right after a click is injected (e.g. click ripple).
        self.on_click: Callable[[int, int], None] | None = None

    def get_cursor_pos(self) -> tuple[int, int]:
        if self.dry_run or sys.platform != "win32":
            return self._virtual_pos
        pt = wintypes.POINT()
        ctypes.windll.user32.GetCursorPos(ctypes.byref(pt))
        return int(pt.x), int(pt.y)

    def _send_inputs(self, inputs: list[INPUT]) -> int:
        if self.dry_run or sys.platform != "win32" or not inputs:
            return len(inputs)
        arr = (INPUT * len(inputs))(*inputs)
        sent = int(ctypes.windll.user32.SendInput(len(inputs), arr, ctypes.sizeof(INPUT)))
        if sent != len(inputs):
            err = ctypes.GetLastError()
            raise RuntimeError(
                f"SendInput injected {sent}/{len(inputs)} event(s) (Win32 error {err}). "
                "Target window may be elevated (UIPI) or unfocused."
            )
        return sent

    def _mouse_input(self, dx: int, dy: int, flags: int, mouse_data: int = 0) -> INPUT:
        inp = INPUT()
        inp.type = INPUT_MOUSE
        inp.u.mi = MOUSEINPUT(dx=dx, dy=dy, mouseData=mouse_data, dwFlags=flags, time=0, dwExtraInfo=0)
        return inp

    def _key_input(self, vk: int, scan: int, flags: int) -> INPUT:
        inp = INPUT()
        inp.type = INPUT_KEYBOARD
        inp.u.ki = KEYBDINPUT(wVk=vk, wScan=scan, dwFlags=flags, time=0, dwExtraInfo=0)
        return inp

    def _move_pointer_os(self, nx: int, ny: int, bounds: object | None = None) -> None:
        """Move the OS pointer via SendInput absolute move so WinUI 3 apps receive move events."""
        if self.use_virtual_screen and bounds is not None:
            left = int(getattr(bounds, "left"))
            top = int(getattr(bounds, "top"))
            width = max(1, int(getattr(bounds, "width")) - 1)
            height = max(1, int(getattr(bounds, "height")) - 1)
            ax = int(round((nx - left) * 65535 / width))
            ay = int(round((ny - top) * 65535 / height))
            self._send_inputs(
                [self._mouse_input(ax, ay, MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK)]
            )
            return
        sw, sh = get_screen_size()
        ax = int(round(nx * 65535 / max(1, sw - 1)))
        ay = int(round(ny * 65535 / max(1, sh - 1)))
        self._send_inputs([self._mouse_input(ax, ay, MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE)])

    def move_cursor(
        self,
        x: int,
        y: int,
        steps: int | None = None,
        duration_sec: float | None = None,
        straight: bool = False,
    ) -> tuple[int, int]:
        """Glide the cursor to (x, y) along a fast, human-like eased arc.

        Uses ease-in-out timing over a slightly curved quadratic Bezier path, with duration
        scaled by distance (short hops are near-instant, long cross-monitor moves stay visible
        but quick). Aborts on Stop or physical mouse override.
        """
        bounds = get_virtual_screen_bounds() if self.use_virtual_screen else None
        if bounds is not None:
            tx, ty = clamp_virtual_point(x, y, bounds.left, bounds.top, bounds.width, bounds.height)
        else:
            width, height = get_screen_size()
            tx, ty = clamp_point(x, y, width, height)

        if self.dry_run or sys.platform != "win32":
            self._virtual_pos = (tx, ty)
            self.history.append(f"move({tx}, {ty})")
            return (tx, ty)

        sx, sy = self.get_cursor_pos()
        dist = math.hypot(tx - sx, ty - sy)
        if duration_sec is None:
            # Fitts-like: base glide + distance term, capped so it always feels snappy.
            base = max(0.0, self.default_glide_sec)
            duration_sec = min(0.32, base + dist / 9000.0) if dist > 2 else 0.0
        if steps is None:
            steps = int(max(4, min(28, dist / 40)))
        steps = max(1, steps)
        step_sleep = duration_sec / steps if duration_sec > 0 else 0.0
        last_expected = (sx, sy)
        prev_expected = (sx, sy)

        # Control point offset perpendicular to the path for a natural slight arc.
        mx, my = (sx + tx) / 2.0, (sy + ty) / 2.0
        if dist > 1:
            px, py = -(ty - sy) / dist, (tx - sx) / dist
        else:
            px, py = 0.0, 0.0
        bend = 0.0 if straight else min(60.0, dist * 0.08) * (1 if (int(sx + sy + tx + ty) % 2 == 0) else -1)
        cxp, cyp = mx + px * bend, my + py * bend

        for i in range(1, steps + 1):
            if not self.dry_run and is_escape_pressed():
                self.control.stop("Escape key pressed.")
                raise InterruptedError("Escape key pressed.")
            if not self.control.wait_if_paused():
                raise InterruptedError("Stopped during cursor movement.")
            actual = self.get_cursor_pos()
            # Guard against false override when async SendInput has not yet drained the prior step.
            d_last = math.hypot(actual[0] - last_expected[0], actual[1] - last_expected[1])
            d_prev = math.hypot(actual[0] - prev_expected[0], actual[1] - prev_expected[1])
            if min(d_last, d_prev) > self.override_threshold_px:
                if self.control.check_physical_mouse_override(
                    last_expected, actual, threshold_px=self.override_threshold_px
                ):
                    raise InterruptedError("Physical mouse override detected.")

            t = i / steps
            e = 4 * t * t * t if t < 0.5 else 1 - ((-2 * t + 2) ** 3) / 2  # easeInOutCubic
            u = 1 - e
            nx = int(round(u * u * sx + 2 * u * e * cxp + e * e * tx))
            ny = int(round(u * u * sy + 2 * u * e * cyp + e * e * ty))
            if i == steps:
                nx, ny = tx, ty
            self._move_pointer_os(nx, ny, bounds)
            ctypes.windll.user32.SetCursorPos(nx, ny)
            prev_expected = last_expected
            last_expected = (nx, ny)
            if self.on_move_step is not None:
                try:
                    self.on_move_step(nx, ny)
                except Exception:
                    pass
            if step_sleep > 0:
                time.sleep(step_sleep)

        self.history.append(f"move({tx}, {ty})")
        return (tx, ty)

    def click(self, x: int, y: int) -> None:
        tx, ty = self.move_cursor(x, y)
        self._send_inputs(
            [
                self._mouse_input(0, 0, MOUSEEVENTF_LEFTDOWN),
                self._mouse_input(0, 0, MOUSEEVENTF_LEFTUP),
            ]
        )
        if self.on_click is not None and not self.dry_run:
            try:
                self.on_click(tx, ty)
            except Exception:
                pass
        self.history.append(f"click({tx}, {ty})")

    def double_click(self, x: int, y: int) -> None:
        tx, ty = self.move_cursor(x, y)
        self._send_inputs(
            [
                self._mouse_input(0, 0, MOUSEEVENTF_LEFTDOWN),
                self._mouse_input(0, 0, MOUSEEVENTF_LEFTUP),
            ]
        )
        if not self.dry_run:
            time.sleep(0.06)
        self._send_inputs(
            [
                self._mouse_input(0, 0, MOUSEEVENTF_LEFTDOWN),
                self._mouse_input(0, 0, MOUSEEVENTF_LEFTUP),
            ]
        )
        self.history.append(f"double_click({tx}, {ty})")

    def right_click(self, x: int, y: int) -> None:
        tx, ty = self.move_cursor(x, y)
        self._send_inputs(
            [
                self._mouse_input(0, 0, MOUSEEVENTF_RIGHTDOWN),
                self._mouse_input(0, 0, MOUSEEVENTF_RIGHTUP),
            ]
        )
        self.history.append(f"right_click({tx}, {ty})")

    def middle_click(self, x: int, y: int) -> None:
        tx, ty = self.move_cursor(x, y)
        self._send_inputs(
            [
                self._mouse_input(0, 0, MOUSEEVENTF_MIDDLEDOWN),
                self._mouse_input(0, 0, MOUSEEVENTF_MIDDLEUP),
            ]
        )
        self.history.append(f"middle_click({tx}, {ty})")

    def drag(self, x1: int, y1: int, x2: int, y2: int) -> None:
        sx, sy = self.move_cursor(x1, y1)
        if not self.dry_run and sys.platform == "win32":
            # Ensure canvas windows (e.g. MS Paint) are foreground-active so WM_MOUSEACTIVATE
            # does not swallow the very first drag stroke, while never focusing our own overlay.
            try:
                user32 = ctypes.windll.user32
                user32.WindowFromPoint.argtypes = [wintypes.POINT]
                user32.WindowFromPoint.restype = wintypes.HWND
                user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
                user32.GetAncestor.restype = wintypes.HWND
                user32.GetForegroundWindow.restype = wintypes.HWND
                user32.SetForegroundWindow.argtypes = [wintypes.HWND]
                user32.SetForegroundWindow.restype = wintypes.BOOL
                user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
                user32.GetWindowThreadProcessId.restype = wintypes.DWORD

                hwnd = user32.WindowFromPoint(wintypes.POINT(int(sx), int(sy)))
                root_hwnd = user32.GetAncestor(hwnd, 2) if hwnd else 0  # GA_ROOT = 2
                owner_pid = wintypes.DWORD(0)
                if root_hwnd:
                    user32.GetWindowThreadProcessId(root_hwnd, ctypes.byref(owner_pid))
                if root_hwnd and owner_pid.value != os.getpid() and root_hwnd != user32.GetForegroundWindow():
                    user32.SetForegroundWindow(root_hwnd)
                    time.sleep(0.08)
            except Exception:
                pass
            bounds = get_virtual_screen_bounds() if self.use_virtual_screen else None
            self._move_pointer_os(sx, sy, bounds)
            time.sleep(0.02)
        self._send_inputs([self._mouse_input(0, 0, MOUSEEVENTF_LEFTDOWN)])
        if not self.dry_run and sys.platform == "win32":
            time.sleep(0.02)
        try:
            ex, ey = self.move_cursor(x2, y2, steps=18, duration_sec=0.25, straight=True)
        finally:
            if not self.dry_run and sys.platform == "win32":
                time.sleep(0.015)
            self._send_inputs([self._mouse_input(0, 0, MOUSEEVENTF_LEFTUP)])
            if not self.dry_run and sys.platform == "win32":
                time.sleep(0.015)
        self.history.append(f"drag({sx}, {sy} -> {ex}, {ey})")

    def scroll(self, delta: int, x: int | None = None, y: int | None = None) -> None:
        if x is not None and y is not None:
            self.move_cursor(x, y)
        # Convert positive/negative wheel notches to DWORD cleanly.
        wheel_data = ctypes.c_uint32(int(delta)).value
        self._send_inputs([self._mouse_input(0, 0, MOUSEEVENTF_WHEEL, mouse_data=wheel_data)])
        self.history.append(f"scroll({delta})")

    def _get_clipboard_state(self) -> tuple[bool, str | None]:
        """Return (is_text_or_empty, previous_text) with retry on clipboard contention."""
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        user32.GetClipboardData.restype = ctypes.c_void_p
        user32.EnumClipboardFormats.argtypes = [wintypes.UINT]
        user32.EnumClipboardFormats.restype = wintypes.UINT
        kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
        kernel32.GlobalLock.restype = ctypes.c_void_p
        kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
        for _ in range(10):
            if user32.OpenClipboard(None):
                break
            time.sleep(0.015)
        else:
            return (False, None)
        try:
            first_fmt = int(user32.EnumClipboardFormats(0))
            if first_fmt == 0:
                return (True, None)  # truly empty clipboard
            if not user32.IsClipboardFormatAvailable(13):  # CF_UNICODETEXT
                return (False, None)  # non-text content (image/files) — do not clobber
            handle = user32.GetClipboardData(13)
            if not handle:
                return (True, None)
            ptr = kernel32.GlobalLock(handle)
            if not ptr:
                return (False, None)
            try:
                return (True, ctypes.wstring_at(ptr))
            finally:
                kernel32.GlobalUnlock(handle)
        finally:
            user32.CloseClipboard()

    def _clear_clipboard(self) -> None:
        user32 = ctypes.windll.user32
        for _ in range(10):
            if user32.OpenClipboard(None):
                try:
                    user32.EmptyClipboard()
                finally:
                    user32.CloseClipboard()
                return
            time.sleep(0.015)

    def _set_clipboard_text(self, text: str) -> None:
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
        kernel32.GlobalAlloc.restype = ctypes.c_void_p
        kernel32.GlobalFree.argtypes = [ctypes.c_void_p]
        kernel32.GlobalFree.restype = ctypes.c_void_p
        kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
        kernel32.GlobalLock.restype = ctypes.c_void_p
        kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
        user32.SetClipboardData.argtypes = [wintypes.UINT, ctypes.c_void_p]
        user32.SetClipboardData.restype = ctypes.c_void_p
        data = text.replace("\r\n", "\n").replace("\n", "\r\n")
        buf = ctypes.create_unicode_buffer(data)
        size = ctypes.sizeof(buf)
        for _ in range(10):
            if user32.OpenClipboard(None):
                break
            time.sleep(0.02)
        else:
            raise RuntimeError("Could not open the clipboard to paste text.")
        try:
            user32.EmptyClipboard()
            hmem = kernel32.GlobalAlloc(0x0002, size)  # GMEM_MOVEABLE
            if not hmem:
                raise RuntimeError("GlobalAlloc failed for clipboard text.")
            ptr = kernel32.GlobalLock(hmem)
            if not ptr:
                kernel32.GlobalFree(hmem)
                raise RuntimeError("GlobalLock failed for clipboard text.")
            try:
                ctypes.memmove(ptr, buf, size)
            finally:
                kernel32.GlobalUnlock(hmem)
            if not user32.SetClipboardData(13, hmem):
                kernel32.GlobalFree(hmem)
                raise RuntimeError("SetClipboardData failed.")
        finally:
            user32.CloseClipboard()

    def _type_keystrokes(self, text: str) -> None:
        per_char_sleep = 0.004
        for ch in text.replace("\r\n", "\n"):
            if ch == "\r":
                continue
            if ch == "\n":
                vk = VK_MAP["enter"]
                inputs = [self._key_input(vk, 0, 0), self._key_input(vk, 0, KEYEVENTF_KEYUP)]
            elif ch == "\t":
                vk = VK_MAP["tab"]
                inputs = [self._key_input(vk, 0, 0), self._key_input(vk, 0, KEYEVENTF_KEYUP)]
            else:
                code = ord(ch)
                if code > 0xFFFF:
                    raw = ch.encode("utf-16-le")
                    units = [int.from_bytes(raw[i : i + 2], "little") for i in range(0, len(raw), 2)]
                    inputs = []
                    for u in units:
                        inputs.append(self._key_input(0, u, KEYEVENTF_UNICODE))
                        inputs.append(self._key_input(0, u, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP))
                else:
                    inputs = [
                        self._key_input(0, code, KEYEVENTF_UNICODE),
                        self._key_input(0, code, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP),
                    ]
            self._send_inputs(inputs)
            if not self.dry_run:
                time.sleep(per_char_sleep)

    def paste_text(self, text: str) -> None:
        """Insert text via clipboard + Ctrl+V, safely restoring previous text or clearing.

        Falls back to direct keystrokes if the clipboard contains non-text data (images/files)
        or if the text matches a secret pattern (to avoid leaking into Windows clipboard history).
        """
        if not self.dry_run and sys.platform == "win32":
            if redact_sensitive_text(text) != text:
                self._type_keystrokes(text)
                logged = redact_sensitive_text(text) if self.redact_logs else text
                self.history.append(f"type_text({logged!r})")
                return
            safe_to_use, previous = self._get_clipboard_state()
            if not safe_to_use:
                self._type_keystrokes(text)
                logged = redact_sensitive_text(text) if self.redact_logs else text
                self.history.append(f"type_text({logged!r})")
                return
            self._set_clipboard_text(text)
            try:
                time.sleep(0.03)
                self.press_keys(("ctrl", "v"))
                if self.history:
                    self.history.pop()
                time.sleep(0.20)
            finally:
                try:
                    if previous is not None:
                        self._set_clipboard_text(previous)
                    else:
                        self._clear_clipboard()
                except RuntimeError:
                    pass
        logged = redact_sensitive_text(text) if self.redact_logs else text
        self.history.append(f"type_text({logged!r})")

    def type_text(self, text: str, keystroke_mode: bool = False) -> None:
        # Use clipboard paste by default for >1 char to avoid Win11 Notepad/Electron
        # VK_PACKET repetition/dropping even on short strings ("The dddd...").
        if not keystroke_mode and len(text) > 1:
            self.paste_text(text)
            return
        self._type_keystrokes(text)
        logged = redact_sensitive_text(text) if self.redact_logs else text
        self.history.append(f"type_text({logged!r})")

    def _vk_scan_flags(self, vk: int, key_up: bool = False) -> tuple[int, int]:
        flags = KEYEVENTF_KEYUP if key_up else 0
        if vk in _EXTENDED_VKS:
            flags |= KEYEVENTF_EXTENDEDKEY
        scan = 0
        if not self.dry_run and sys.platform == "win32":
            try:
                user32 = ctypes.windll.user32
                user32.MapVirtualKeyW.argtypes = [wintypes.UINT, wintypes.UINT]
                user32.MapVirtualKeyW.restype = wintypes.UINT
                scan = int(user32.MapVirtualKeyW(int(vk), 0))
            except Exception:
                scan = 0
        return scan, flags

    def press_keys(self, keys: tuple[str, ...] | list[str]) -> None:
        vks = [resolve_vk(k) for k in keys]
        if self.dry_run or sys.platform != "win32":
            inputs = [self._key_input(vk, 0, 0) for vk in vks]
            inputs.extend(self._key_input(vk, 0, KEYEVENTF_KEYUP) for vk in reversed(vks))
            self._send_inputs(inputs)
            self.history.append(f"press_keys({list(keys)})")
            return

        mod_vks = [vk for vk in vks if vk in _MODIFIER_VKS]
        key_vks = [vk for vk in vks if vk not in _MODIFIER_VKS]
        if mod_vks and key_vks:
            # Separate modifier down -> dwell -> key down/up -> dwell -> modifier up so
            # Win11 XAML/WinUI3 apps (e.g. modern Notepad) do not drop Ctrl/Alt/Shift combos.
            down_mods: list[int] = []
            try:
                for vk in mod_vks:
                    scan, flags = self._vk_scan_flags(vk, key_up=False)
                    self._send_inputs([self._key_input(vk, scan, flags)])
                    down_mods.append(vk)
                time.sleep(0.015)
                body_inputs: list[INPUT] = []
                for vk in key_vks:
                    scan, flags = self._vk_scan_flags(vk, key_up=False)
                    body_inputs.append(self._key_input(vk, scan, flags))
                for vk in reversed(key_vks):
                    scan, flags = self._vk_scan_flags(vk, key_up=True)
                    body_inputs.append(self._key_input(vk, scan, flags))
                self._send_inputs(body_inputs)
                time.sleep(0.01)
            finally:
                if down_mods:
                    up_inputs: list[INPUT] = []
                    for vk in reversed(down_mods):
                        scan, flags = self._vk_scan_flags(vk, key_up=True)
                        up_inputs.append(self._key_input(vk, scan, flags))
                    self._send_inputs(up_inputs)
        else:
            inputs = []
            for vk in vks:
                scan, flags = self._vk_scan_flags(vk, key_up=False)
                inputs.append(self._key_input(vk, scan, flags))
            for vk in reversed(vks):
                scan, flags = self._vk_scan_flags(vk, key_up=True)
                inputs.append(self._key_input(vk, scan, flags))
            self._send_inputs(inputs)
        self.history.append(f"press_keys({list(keys)})")

    def open_app(self, app_name: str) -> None:
        raw = app_name.strip()
        target = SAFE_APP_ALIASES.get(raw.lower(), raw)
        if not self.dry_run and sys.platform == "win32":
            if target.lower() in ("winword.exe", "winword.exe /w"):
                # Word is usually registered in App Paths rather than on PATH.
                winword_exe = "winword.exe"
                try:
                    import winreg

                    with winreg.OpenKey(
                        winreg.HKEY_LOCAL_MACHINE,
                        r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\winword.exe",
                    ) as key:
                        resolved, _ = winreg.QueryValueEx(key, "")
                        if resolved and os.path.isfile(resolved):
                            winword_exe = resolved
                except OSError:
                    pass
                if target.lower().endswith(" /w"):
                    subprocess.Popen([winword_exe, "/w"], shell=False)
                else:
                    os.startfile(winword_exe)
            elif target.startswith(("http://", "https://")):
                ctypes.windll.shell32.ShellExecuteW(None, "open", target, None, None, 1)
            else:
                os.startfile(target)  # noqa: S606 - validated non-shell launch
        logged_raw = redact_sensitive_text(raw) if self.redact_logs else raw
        self.history.append(f"open_app({logged_raw!r})")
