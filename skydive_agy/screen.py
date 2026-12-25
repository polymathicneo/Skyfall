"""DPI-aware Windows screen capture, frame diffing, and window enumeration."""

from __future__ import annotations

import ctypes
import sys
import time
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageGrab


def ensure_dpi_aware() -> None:
    """Enable per-monitor DPI awareness v2 so screen coordinates match Win32 input."""
    if sys.platform != "win32":
        return
    try:
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
        return
    except Exception:
        pass
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass


def get_screen_size() -> tuple[int, int]:
    """Return primary monitor width and height in physical pixels."""
    if sys.platform == "win32":
        user32 = ctypes.windll.user32
        return int(user32.GetSystemMetrics(0)), int(user32.GetSystemMetrics(1))
    return (1920, 1080)


@dataclass(frozen=True)
class VirtualScreenBounds:
    """Bounding box of the entire multi-monitor virtual desktop in physical pixels."""

    left: int
    top: int
    width: int
    height: int

    @property
    def right(self) -> int:
        return self.left + self.width

    @property
    def bottom(self) -> int:
        return self.top + self.height


@dataclass(frozen=True)
class MonitorInfo:
    """Physical bounds and effective DPI scaling for a single attached display."""

    device: str
    left: int
    top: int
    right: int
    bottom: int
    dpi_x: int
    dpi_y: int
    scale_percent: int
    is_primary: bool

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top


class _MONITORINFOEXW(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("rcMonitor", wintypes.RECT),
        ("rcWork", wintypes.RECT),
        ("dwFlags", wintypes.DWORD),
        ("szDevice", wintypes.WCHAR * 32),
    ]


def get_virtual_screen_bounds() -> VirtualScreenBounds:
    """Return combined bounds across all attached monitors in physical pixels."""
    if sys.platform == "win32":
        user32 = ctypes.windll.user32
        left = int(user32.GetSystemMetrics(76))   # SM_XVIRTUALSCREEN
        top = int(user32.GetSystemMetrics(77))    # SM_YVIRTUALSCREEN
        width = int(user32.GetSystemMetrics(78))  # SM_CXVIRTUALSCREEN
        height = int(user32.GetSystemMetrics(79)) # SM_CYVIRTUALSCREEN
        if width > 0 and height > 0:
            return VirtualScreenBounds(left=left, top=top, width=width, height=height)
    w, h = get_screen_size()
    return VirtualScreenBounds(left=0, top=0, width=w, height=h)


def enumerate_monitors() -> list[MonitorInfo]:
    """Enumerate attached monitors with physical pixel bounds and effective DPI scaling."""
    if sys.platform != "win32":
        w, h = get_screen_size()
        return [
            MonitorInfo(
                device="VIRTUAL",
                left=0,
                top=0,
                right=w,
                bottom=h,
                dpi_x=96,
                dpi_y=96,
                scale_percent=100,
                is_primary=True,
            )
        ]

    user32 = ctypes.windll.user32
    shcore = getattr(ctypes.windll, "shcore", None)
    monitors: list[MonitorInfo] = []

    monitor_enum_proc = ctypes.WINFUNCTYPE(
        wintypes.BOOL,
        wintypes.HMONITOR,
        wintypes.HDC,
        ctypes.POINTER(wintypes.RECT),
        wintypes.LPARAM,
    )

    def _callback(hmonitor: int, _hdc: int, _lprect: object, _lparam: int) -> bool:
        info = _MONITORINFOEXW()
        info.cbSize = ctypes.sizeof(_MONITORINFOEXW)
        if not user32.GetMonitorInfoW(hmonitor, ctypes.byref(info)):
            return True
        dpi_x = ctypes.c_uint(96)
        dpi_y = ctypes.c_uint(96)
        if shcore is not None:
            try:
                # MDT_EFFECTIVE_DPI = 0
                hr = shcore.GetDpiForMonitor(hmonitor, 0, ctypes.byref(dpi_x), ctypes.byref(dpi_y))
                if hr != 0:
                    dpi_x.value, dpi_y.value = 96, 96
            except Exception:
                dpi_x.value, dpi_y.value = 96, 96
        scale = int(round((dpi_x.value / 96.0) * 100))
        monitors.append(
            MonitorInfo(
                device=str(info.szDevice),
                left=int(info.rcMonitor.left),
                top=int(info.rcMonitor.top),
                right=int(info.rcMonitor.right),
                bottom=int(info.rcMonitor.bottom),
                dpi_x=int(dpi_x.value),
                dpi_y=int(dpi_y.value),
                scale_percent=scale,
                is_primary=bool(info.dwFlags & 1),  # MONITORINFOF_PRIMARY
            )
        )
        return True

    user32.EnumDisplayMonitors(0, 0, monitor_enum_proc(_callback), 0)
    return monitors


def image_point_to_screen(px: int, py: int, origin_x: int = 0, origin_y: int = 0) -> tuple[int, int]:
    """Translate image-relative pixel coordinates into virtual desktop coordinates."""
    return int(px) + int(origin_x), int(py) + int(origin_y)


def get_active_window_title() -> str:
    """Return the title of the current foreground window on Windows."""
    if sys.platform != "win32":
        return ""
    user32 = ctypes.windll.user32
    hwnd = user32.GetForegroundWindow()
    if not hwnd:
        return ""
    length = user32.GetWindowTextLengthW(hwnd)
    if length <= 0:
        return ""
    buf = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(hwnd, buf, length + 1)
    return buf.value.strip()


def list_visible_windows(limit: int = 12) -> list[str]:
    """Return titles of top-level visible windows (most useful desktop context)."""
    if sys.platform != "win32":
        return []
    user32 = ctypes.windll.user32
    titles: list[str] = []
    seen: set[str] = set()

    enum_proc_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def _callback(hwnd: int, _lparam: int) -> bool:
        if len(titles) >= limit:
            return False
        if not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value.strip()
        if title and title not in seen:
            seen.add(title)
            titles.append(title)
        return True

    user32.EnumWindows(enum_proc_type(_callback), 0)
    return titles


def compute_frame_diff_ratio(prev_arr: np.ndarray | None, curr_arr: np.ndarray) -> float:
    """Compute normalized mean absolute difference [0.0, 1.0] between two RGB frames."""
    if prev_arr is None or prev_arr.shape != curr_arr.shape:
        return 1.0
    diff = np.abs(curr_arr.astype(np.int16) - prev_arr.astype(np.int16))
    return float(diff.mean() / 255.0)


@dataclass(frozen=True)
class ScreenFrame:
    """Captured screenshot frame with desktop metadata."""

    path: Path
    width: int
    height: int
    timestamp: float
    active_window_title: str
    visible_windows: tuple[str, ...]
    changed_ratio: float
    origin_x: int = 0
    origin_y: int = 0
    monitors: tuple[MonitorInfo, ...] = ()
    frame_id: int = 0
    capture_ms: int = 0


def grab_screen_image(
    bbox: tuple[int, int, int, int] | None = None,
    all_screens: bool = True,
) -> Image.Image:
    """Capture a screen region or full desktop as RGB PIL Image (fast `mss` with Pillow fallback)."""
    try:
        import mss  # type: ignore[import-not-found]

        mss_cls = getattr(mss, "MSS", mss.mss)
        with mss_cls() as sct:
            if bbox is not None:
                left, top, right, bottom = (int(v) for v in bbox)
                region = {
                    "left": left,
                    "top": top,
                    "width": max(1, right - left),
                    "height": max(1, bottom - top),
                }
                shot = sct.grab(region)
            else:
                mon = sct.monitors[0] if all_screens else sct.monitors[1]
                shot = sct.grab(mon)
            return Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
    except Exception:
        return ImageGrab.grab(bbox=bbox, all_screens=all_screens).convert("RGB")


class ScreenObserver:
    """Captures screenshots into a bounded ring buffer and tracks visual diffs."""

    def __init__(
        self,
        frames_dir: Path,
        max_frames_kept: int = 5,
        all_screens: bool = False,
        grab_fn: Callable[[], Image.Image] | None = None,
    ) -> None:
        ensure_dpi_aware()
        self.frames_dir = frames_dir
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.max_frames_kept = max(1, max_frames_kept)
        self.all_screens = all_screens
        self._grab_fn = grab_fn
        self._prev_thumb: np.ndarray | None = None
        self._frame_index = 0

    def capture(self) -> ScreenFrame:
        """Capture the current screen, save PNG, compute diff vs. previous frame."""
        origin_x, origin_y = 0, 0
        monitors: tuple[MonitorInfo, ...] = ()
        if self._grab_fn is not None:
            image = self._grab_fn()
        else:
            if self.all_screens:
                bounds = get_virtual_screen_bounds()
                origin_x, origin_y = bounds.left, bounds.top
            monitors = tuple(enumerate_monitors())
            image = grab_screen_image(all_screens=self.all_screens)
        rgb = image.convert("RGB")
        width, height = rgb.size

        # Downsample for fast, low-memory diff computation.
        thumb = np.asarray(rgb.resize((160, 90)), dtype=np.uint8)
        changed_ratio = compute_frame_diff_ratio(self._prev_thumb, thumb)
        self._prev_thumb = thumb

        self._frame_index += 1
        ts = time.time()
        out_path = self.frames_dir / f"frame_{int(ts * 1000)}_{self._frame_index:04d}.png"
        rgb.save(out_path, format="PNG")
        self._prune_old_frames()

        return ScreenFrame(
            path=out_path,
            width=width,
            height=height,
            timestamp=ts,
            active_window_title=get_active_window_title(),
            visible_windows=tuple(list_visible_windows(limit=10)),
            changed_ratio=changed_ratio,
            origin_x=origin_x,
            origin_y=origin_y,
            monitors=monitors,
            frame_id=self._frame_index,
            capture_ms=int(ts * 1000),
        )

    def cleanup(self) -> int:
        """Delete all retained frame PNGs to minimize on-disk screenshot retention."""
        removed = 0
        for frame in self.frames_dir.glob("frame_*.png"):
            try:
                frame.unlink()
                removed += 1
            except OSError:
                pass
        self._prev_thumb = None
        return removed

    def _prune_old_frames(self) -> None:
        frames = sorted(self.frames_dir.glob("frame_*.png"), key=lambda p: p.stat().st_mtime)
        excess = len(frames) - self.max_frames_kept
        if excess > 0:
            for old in frames[:excess]:
                try:
                    old.unlink()
                except OSError:
                    pass
