"""Full-screen click-through transparent visual pointer and annotation overlay."""

from __future__ import annotations

import ctypes
import sys
import tkinter as tk
from ctypes import wintypes

from ..screen import get_virtual_screen_bounds

TRANSPARENT_KEY = "#010203"

# Win32 extended window styles for click-through, non-activating topmost overlay
GWL_EXSTYLE = -20
GA_ROOT = 2
HWND_TOPMOST = -1
SWP_NOSIZE = 0x0001
SWP_NOMOVE = 0x0002
SWP_NOACTIVATE = 0x0010
SWP_FRAMECHANGED = 0x0020
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_NOACTIVATE = 0x08000000
_REQUIRED_EXSTYLE = WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE


def _apply_click_through(hwnd: int) -> None:
    if sys.platform != "win32" or not hwnd:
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
    if (style & _REQUIRED_EXSTYLE) != _REQUIRED_EXSTYLE:
        set_long(hwnd, GWL_EXSTYLE, style | _REQUIRED_EXSTYLE)
    user32.SetWindowPos(
        hwnd,
        HWND_TOPMOST,
        0,
        0,
        0,
        0,
        SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_FRAMECHANGED,
    )


class PointerOverlay:
    """Renders AI pointer glyphs, click ripples, and target bounding boxes above all windows."""

    def __init__(self, master: tk.Misc) -> None:
        self.master = master
        self.win = tk.Toplevel(master)
        self.win.overrideredirect(True)
        self.win.attributes("-topmost", True)
        self.win.configure(bg=TRANSPARENT_KEY)
        if sys.platform == "win32":
            try:
                self.win.attributes("-transparentcolor", TRANSPARENT_KEY)
            except tk.TclError:
                pass

        bounds = get_virtual_screen_bounds()
        self._origin_x = bounds.left
        self._origin_y = bounds.top
        self._width = bounds.width
        self._height = bounds.height
        self.win.geometry(f"{self._width}x{self._height}+{self._origin_x}+{self._origin_y}")

        self.canvas = tk.Canvas(
            self.win,
            width=self._width,
            height=self._height,
            bg=TRANSPARENT_KEY,
            highlightthickness=0,
            bd=0,
        )
        self.canvas.pack(fill="both", expand=True)

        self.win.update_idletasks()
        self._ensure_click_through()

        self._clear_job: str | None = None
        self._visible = False
        self.win.withdraw()

    def _get_outer_hwnd(self) -> int:
        if sys.platform != "win32":
            return 0
        user32 = ctypes.windll.user32
        user32.IsWindow.argtypes = [wintypes.HWND]
        user32.IsWindow.restype = wintypes.BOOL
        user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
        user32.GetAncestor.restype = wintypes.HWND
        try:
            # Tk Toplevel uses `frame()` for the outer Win32 HWND (not inner `winfo_id()`).
            outer_hwnd = int(self.win.frame(), 16)
            if outer_hwnd and user32.IsWindow(outer_hwnd):
                return outer_hwnd
        except Exception:
            pass
        try:
            inner = int(self.win.winfo_id())
            root_hwnd = int(user32.GetAncestor(inner, GA_ROOT) or 0)
            return root_hwnd or inner
        except Exception:
            return 0

    def get_hwnd(self) -> int:
        """Return the outer Win32 HWND for this overlay window, or 0 if unavailable."""
        return self._get_outer_hwnd()

    def _ensure_click_through(self) -> None:
        if sys.platform != "win32":
            return
        try:
            hwnd = self._get_outer_hwnd()
            if hwnd:
                _apply_click_through(hwnd)
        except Exception:
            pass

    def _sync_bounds(self) -> None:
        bounds = get_virtual_screen_bounds()
        if (
            bounds.left == self._origin_x
            and bounds.top == self._origin_y
            and bounds.width == self._width
            and bounds.height == self._height
        ):
            return
        self._origin_x = bounds.left
        self._origin_y = bounds.top
        self._width = bounds.width
        self._height = bounds.height
        self.win.geometry(f"{self._width}x{self._height}+{self._origin_x}+{self._origin_y}")
        self.canvas.configure(width=self._width, height=self._height)

    def _reveal_topmost(self) -> None:
        """Show overlay once without spamming deiconify/lift on every cursor glide step."""
        if self._visible:
            return
        self._sync_bounds()
        try:
            self.win.deiconify()
        except tk.TclError:
            return
        self._ensure_click_through()
        self._visible = True

    def _schedule_clear(self, duration_ms: int = 2400) -> None:
        if self._clear_job is not None:
            try:
                self.win.after_cancel(self._clear_job)
            except tk.TclError:
                pass
        try:
            self._clear_job = self.win.after(max(50, int(duration_ms)), self.clear)
        except tk.TclError:
            self._clear_job = None

    def clear(self) -> None:
        if self._clear_job is not None:
            try:
                self.win.after_cancel(self._clear_job)
            except tk.TclError:
                pass
            self._clear_job = None
        try:
            self.canvas.delete("all")
        except tk.TclError:
            pass
        self._visible = False
        try:
            self.win.withdraw()
        except tk.TclError:
            pass

    def _to_canvas(self, x: int, y: int) -> tuple[int, int]:
        return int(x) - self._origin_x, int(y) - self._origin_y

    def show_pointer(self, x: int, y: int, label: str = "", duration_ms: int = 2200) -> None:
        """Draw Skydive-inspired cyan-blue AI pointer and ripple at virtual (x, y)."""
        cx, cy = self._to_canvas(x, y)
        self.canvas.delete("all")
        # Outer ripple rings
        self.canvas.create_oval(cx - 24, cy - 24, cx + 24, cy + 24, outline="#4ECAFB", width=2)
        self.canvas.create_oval(cx - 12, cy - 12, cx + 12, cy + 12, outline="#9BE3FB", width=2)
        # Cursor triangle (inspired by CUACursor)
        pts = [cx, cy, cx, cy + 24, cx + 7, cy + 18, cx + 15, cy + 22, cx + 18, cy + 17, cx + 10, cy + 13, cx + 17, cy + 12]
        self.canvas.create_polygon(pts, fill="#37A7FB", outline="#FFFFFF", width=2)
        if label:
            tx = cx + 26
            ty = max(16, cy - 6)
            self.canvas.create_rectangle(
                tx - 6, ty - 12, tx + max(90, len(label) * 7 + 12), ty + 14,
                fill="#202226", outline="#4ECAFB", width=1,
            )
            self.canvas.create_text(tx, ty + 1, text=label, anchor="w", fill="#F2F6FA", font=("Segoe UI", 9, "bold"))
        self._reveal_topmost()
        self._schedule_clear(duration_ms)

    def show_paused_cursor(self, x: int, y: int, label: str = "Paused", duration_ms: int = 2200) -> None:
        """Draw frozen IceCursor indicator (inspired by Skydive.xaml IceCursor)."""
        cx, cy = self._to_canvas(x, y)
        self.canvas.delete("all")
        pts = [cx, cy, cx, cy + 24, cx + 7, cy + 18, cx + 15, cy + 22, cx + 18, cy + 17, cx + 10, cy + 13, cx + 17, cy + 12]
        self.canvas.create_polygon(pts, fill="#051A38", outline="#E3FCFF", width=1)
        if label:
            tx = cx + 26
            ty = max(16, cy - 6)
            self.canvas.create_rectangle(
                tx - 6, ty - 12, tx + max(72, len(label) * 7 + 12), ty + 14,
                fill="#051A38", outline="#E3FCFF", width=1,
            )
            self.canvas.create_text(tx, ty + 1, text=label, anchor="w", fill="#E3FCFF", font=("Segoe UI", 9, "bold"))
        self._reveal_topmost()
        self._schedule_clear(duration_ms)

    def show_box(
        self,
        box: tuple[int, int, int, int],
        label: str = "",
        color: str = "#4ECAFB",
        duration_ms: int = 2800,
    ) -> None:
        """Highlight a target rectangle [x1, y1, x2, y2] in virtual desktop coordinates."""
        x1, y1 = self._to_canvas(box[0], box[1])
        x2, y2 = self._to_canvas(box[2], box[3])
        self.canvas.delete("all")
        self.canvas.create_rectangle(x1, y1, x2, y2, outline=color, width=3)
        self.canvas.create_rectangle(x1 - 3, y1 - 3, x2 + 3, y2 + 3, outline="#9BE3FB", width=1)
        if label:
            ly = max(16, y1 - 14)
            self.canvas.create_rectangle(
                x1, ly - 11, x1 + max(100, len(label) * 7 + 14), ly + 11,
                fill="#202226", outline=color, width=1,
            )
            self.canvas.create_text(x1 + 7, ly, text=label, anchor="w", fill="#F2F6FA", font=("Segoe UI", 9, "bold"))
        self._reveal_topmost()
        self._schedule_clear(duration_ms)

    def show_arrow(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        label: str = "",
        color: str = "#4ECAFB",
        duration_ms: int = 2400,
    ) -> None:
        """Draw a guidance arrow from virtual (x1, y1) to (x2, y2) with optional label pill."""
        cx1, cy1 = self._to_canvas(x1, y1)
        cx2, cy2 = self._to_canvas(x2, y2)
        self.canvas.delete("all")
        # Subtle dark backing for legibility across bright and dark windows
        self.canvas.create_line(
            cx1, cy1, cx2, cy2,
            fill="#202226", width=5, arrow=tk.LAST, arrowshape=(15, 19, 7), capstyle="round",
        )
        self.canvas.create_line(
            cx1, cy1, cx2, cy2,
            fill=color, width=3, arrow=tk.LAST, arrowshape=(14, 18, 6), capstyle="round",
        )
        self.canvas.create_oval(cx1 - 4, cy1 - 4, cx1 + 4, cy1 + 4, fill=color, outline="#FFFFFF", width=1)
        if label:
            mx = (cx1 + cx2) // 2
            my = max(16, (cy1 + cy2) // 2 - 18)
            half_w = max(46, (len(label) * 7 + 14) // 2)
            self.canvas.create_rectangle(
                mx - half_w, my - 11, mx + half_w, my + 11,
                fill="#202226", outline=color, width=1,
            )
            self.canvas.create_text(
                mx, my, text=label, anchor="center", fill="#F2F6FA", font=("Segoe UI", 9, "bold"),
            )
        self._reveal_topmost()
        self._schedule_clear(duration_ms)

    def show_agent_cursor(self, x: int, y: int, label: str = "", duration_ms: int = 1600) -> None:
        """Draw the distinct AI-agent cursor (violet arrow + glow + 'AI' badge) at virtual (x, y).

        Only redraws items tagged 'agent', so target boxes stay visible while the cursor glides.
        Designed to look clearly different from the normal Windows pointer so the user always
        knows when the assistant (not the user) is moving the mouse.
        """
        cx, cy = self._to_canvas(x, y)
        c = self.canvas
        c.delete("agent")
        # Soft glow halo
        c.create_oval(cx - 18, cy - 18, cx + 18, cy + 18, outline="#C9A7FF", width=2, tags="agent")
        c.create_oval(cx - 9, cy - 9, cx + 9, cy + 9, outline="#E7D9FF", width=1, tags="agent")
        # Violet arrow with white outline (shifted 1px for a subtle dark shadow underneath)
        arrow = [cx, cy, cx, cy + 26, cx + 7, cy + 19, cx + 13, cy + 31, cx + 18, cy + 28, cx + 12, cy + 17, cx + 21, cy + 17]
        shadow = [v + 2 for v in arrow]
        c.create_polygon(shadow, fill="#1B1030", outline="", tags="agent")
        c.create_polygon(arrow, fill="#8B5CF6", outline="#FFFFFF", width=2, tags="agent")
        # "AI" badge
        bx, by = cx + 22, cy + 26
        c.create_rectangle(bx, by, bx + 24, by + 16, fill="#EC4899", outline="#FFFFFF", width=1, tags="agent")
        c.create_text(bx + 12, by + 8, text="AI", fill="#FFFFFF", font=("Segoe UI", 8, "bold"), tags="agent")
        if label:
            disp_label = label if len(label) <= 36 else label[:33] + "..."
            tx = bx + 30
            c.create_rectangle(
                tx - 4, by - 1, tx + max(60, len(disp_label) * 7 + 10), by + 17,
                fill="#1B1030", outline="#8B5CF6", width=1, tags="agent",
            )
            c.create_text(tx + 2, by + 8, text=disp_label, anchor="w", fill="#F5F0FF", font=("Segoe UI", 8, "bold"), tags="agent")
        self._reveal_topmost()
        self._schedule_clear(duration_ms)

    def pulse_click(self, x: int, y: int) -> None:
        """Draw a quick pink click ripple under the agent cursor."""
        cx, cy = self._to_canvas(x, y)
        self.canvas.delete("ripple")
        self.canvas.create_oval(cx - 14, cy - 14, cx + 14, cy + 14, outline="#EC4899", width=3, tags=("agent", "ripple"))
        self.canvas.create_oval(cx - 26, cy - 26, cx + 26, cy + 26, outline="#F9A8D4", width=1, tags=("agent", "ripple"))
        self._reveal_topmost()
        self._schedule_clear(1400)

    def destroy(self) -> None:
        self.clear()
        try:
            self.win.destroy()
        except tk.TclError:
            pass
