"""Direct desktop-control bridge reusing Skydive-AGY modules without nested `agy.exe` calls.

Enables the live Antigravity Voice session (or any local caller) to inspect windows,
capture DPI-aware screenshots, and execute safety-checked Win32 action batches directly
on the user's existing Antigravity quota — zero MCP, zero separate API key, zero
nested CLI JSON round-trips.
"""

from __future__ import annotations

import ctypes
import json
import sys
import time
from ctypes import wintypes
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from .audit import RedactedAuditLog
from .input_win32 import Win32InputController, is_escape_pressed
from .models import DesktopAction, _parse_action
from .safety import ExecutionControl, assess_action, redact_sensitive_text
from .screen import (
    ScreenObserver,
    ensure_dpi_aware,
    enumerate_monitors,
    get_active_window_title,
    grab_screen_image,
    list_visible_windows,
)


@dataclass(frozen=True)
class WindowMatch:
    """Visible top-level window metadata in DPI-aware physical pixels."""

    hwnd: int
    title: str
    left: int
    top: int
    right: int
    bottom: int
    width: int
    height: int
    is_minimized: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _read_window_rect(hwnd: int) -> tuple[int, int, int, int]:
    rect = wintypes.RECT()
    ctypes.windll.user32.GetWindowRect(hwnd, ctypes.byref(rect))
    return int(rect.left), int(rect.top), int(rect.right), int(rect.bottom)


def find_windows(
    title_substring: str | None = None,
    limit: int = 20,
    include_minimized: bool = False,
) -> list[WindowMatch]:
    """Enumerate visible non-empty top-level windows using standard Win32 APIs."""
    ensure_dpi_aware()
    if sys.platform != "win32":
        return []

    user32 = ctypes.windll.user32
    needle = title_substring.strip().lower() if title_substring else None
    matches: list[WindowMatch] = []

    enum_proc_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def _callback(hwnd: int, _lparam: int) -> bool:
        if len(matches) >= limit:
            return False
        if not user32.IsWindowVisible(hwnd):
            return True
        is_min = bool(user32.IsIconic(hwnd))
        if is_min and not include_minimized:
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value.strip()
        if not title:
            return True
        if needle and needle not in title.lower():
            return True
        left, top, right, bottom = _read_window_rect(hwnd)
        width = right - left
        height = bottom - top
        if not is_min and (width <= 0 or height <= 0):
            return True
        matches.append(
            WindowMatch(
                hwnd=int(hwnd),
                title=title,
                left=left,
                top=top,
                right=right,
                bottom=bottom,
                width=max(0, width),
                height=max(0, height),
                is_minimized=is_min,
            )
        )
        return True

    user32.EnumWindows(enum_proc_type(_callback), 0)
    return matches


def focus_window(title_substring: str) -> WindowMatch | None:
    """Restore (if minimized) and bring the best-matching window to the foreground."""
    ensure_dpi_aware()
    if sys.platform != "win32":
        return None
    needle = title_substring.strip().lower()
    if not needle:
        return None

    candidates = find_windows(title_substring=needle, limit=40, include_minimized=True)
    if not candidates:
        return None

    # Prefer exact case-insensitive title match first, then first substring match.
    best = next((w for w in candidates if w.title.lower() == needle), candidates[0])
    user32 = ctypes.windll.user32
    hwnd = int(best.hwnd)
    if user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, 9)  # SW_RESTORE
        time.sleep(0.12)
    user32.SetForegroundWindow(hwnd)
    time.sleep(0.08)

    left, top, right, bottom = _read_window_rect(hwnd)
    return WindowMatch(
        hwnd=hwnd,
        title=best.title,
        left=left,
        top=top,
        right=right,
        bottom=bottom,
        width=max(0, right - left),
        height=max(0, bottom - top),
        is_minimized=bool(user32.IsIconic(hwnd)),
    )


def _prune_frames(frames_dir: Path, max_frames_kept: int) -> None:
    cap = max(1, int(max_frames_kept))
    frames = sorted(frames_dir.glob("frame_*.png"), key=lambda p: p.stat().st_mtime)
    excess = len(frames) - cap
    if excess > 0:
        for old in frames[:excess]:
            try:
                old.unlink()
            except OSError:
                pass


def observe_desktop(
    frames_dir: Path,
    *,
    window_title: str | None = None,
    primary_only: bool = False,
    max_width: int | None = None,
    out_path: Path | None = None,
    max_frames_kept: int = 5,
    som: bool = False,
    som_limit: int = 60,
    uia_worker: Any = None,
) -> dict[str, Any]:
    """Capture a window crop or virtual desktop PNG and return coordinate-mapping metadata."""
    ensure_dpi_aware()
    frames_dir.mkdir(parents=True, exist_ok=True)
    matched: WindowMatch | None = None

    if window_title:
        matched = focus_window(window_title)
        if matched is None:
            raise LookupError(f"No visible window matching '{window_title}'.")
        bbox = (matched.left, matched.top, matched.right, matched.bottom)
        rgb = grab_screen_image(bbox=bbox, all_screens=True)
        origin_x, origin_y = matched.left, matched.top
        active_window = get_active_window_title()
        visible = list_visible_windows(limit=12)
        monitors = enumerate_monitors()
        dest = Path(out_path) if out_path else (frames_dir / f"frame_{int(time.time() * 1000)}_direct.png")
        dest.parent.mkdir(parents=True, exist_ok=True)
    else:
        observer = ScreenObserver(
            frames_dir=frames_dir,
            max_frames_kept=max_frames_kept,
            all_screens=not primary_only,
        )
        frame = observer.capture()
        rgb = Image.open(frame.path).convert("RGB")
        origin_x, origin_y = frame.origin_x, frame.origin_y
        active_window = frame.active_window_title
        visible = list(frame.visible_windows)
        monitors = list(frame.monitors)
        dest = Path(out_path) if out_path else frame.path
        if out_path and dest != frame.path:
            dest.parent.mkdir(parents=True, exist_ok=True)

    orig_w, orig_h = rgb.size
    scale_x = 1.0
    scale_y = 1.0
    if max_width is not None and max_width > 0 and orig_w > max_width:
        new_w = int(max_width)
        new_h = max(1, int(round(orig_h * (new_w / orig_w))))
        rgb = rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)
        scale_x = orig_w / new_w
        scale_y = orig_h / new_h

    som_marks_payload: list[dict[str, Any]] = []
    if som:
        from .som import annotate_set_of_marks, save_som_marks
        from .uia_win32 import query_window_elements_fast

        target_for_som = matched.title if matched is not None else active_window
        if target_for_som:
            try:
                _wm, elements, _backend, _ms = query_window_elements_fast(
                    target_for_som,
                    limit=som_limit,
                    worker=uia_worker,
                    focus=False,
                )
                rgb, marks = annotate_set_of_marks(
                    rgb,
                    elements,
                    origin_x=origin_x,
                    origin_y=origin_y,
                    scale_x=scale_x,
                    scale_y=scale_y,
                    max_marks=som_limit,
                )
                save_som_marks(frames_dir.parent / "som_marks.json", marks, window_title=target_for_som)
                som_marks_payload = [m.to_dict() for m in marks]
            except Exception:
                som_marks_payload = []

    rgb.save(dest, format="PNG")
    if out_path is None:
        _prune_frames(frames_dir, max_frames_kept)

    result: dict[str, Any] = {
        "path": str(dest),
        "width": int(rgb.width),
        "height": int(rgb.height),
        "orig_width": int(orig_w),
        "orig_height": int(orig_h),
        "origin_x": int(origin_x),
        "origin_y": int(origin_y),
        "scale_x": round(float(scale_x), 6),
        "scale_y": round(float(scale_y), 6),
        "active_window": active_window,
        "visible_windows": visible,
        "monitors": [asdict(m) for m in monitors],
        "matched_window": matched.to_dict() if matched else None,
    }
    if som:
        result["som_count"] = len(som_marks_payload)
        result["marks"] = som_marks_payload
    return result


def _normalize_action_dict(item: Any) -> Any:
    if not isinstance(item, dict):
        return item
    normalized = dict(item)
    if "type" not in normalized and "action" in normalized:
        normalized["type"] = normalized.pop("action")
    if "app_name" not in normalized and "app" in normalized:
        normalized["app_name"] = normalized.pop("app")
    if "duration_ms" not in normalized and "seconds" in normalized:
        raw_sec = normalized.pop("seconds")
        if isinstance(raw_sec, bool) or not isinstance(raw_sec, (int, float)):
            raise ValueError(f"Action field 'seconds' must be numeric, got {raw_sec!r}")
        normalized["duration_ms"] = int(round(float(raw_sec) * 1000))
    return normalized


def parse_action_list(raw: str | dict[str, Any] | list[Any]) -> list[DesktopAction]:
    """Parse a JSON string, single action dict, list of dicts, or {'actions': [...]}."""
    data: Any
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            raise ValueError("Action JSON input is empty.")
        data = json.loads(text)
    else:
        data = raw

    if isinstance(data, dict) and "actions" in data and isinstance(data["actions"], list):
        items = data["actions"]
    elif isinstance(data, dict):
        items = [data]
    elif isinstance(data, list):
        items = data
    else:
        raise ValueError(f"Expected JSON object or array of actions, got {type(data).__name__}")

    if not items:
        return []
    return [_parse_action(_normalize_action_dict(item)) for item in items]


def _map_point(px: int, py: int, origin_x: int, origin_y: int, scale_x: float, scale_y: float) -> tuple[int, int]:
    return int(round(px * scale_x)) + int(origin_x), int(round(py * scale_y)) + int(origin_y)


def _format_action_label(action: DesktopAction) -> str:
    if action.label:
        return action.label
    if action.type == "open_app" and action.app_name:
        return f"open_app({action.app_name})"
    if action.type == "type_text":
        return "type_text"
    if action.type == "press_keys" and action.keys:
        return f"press_keys({'+'.join(action.keys)})"
    return action.type


def execute_actions(
    actions: list[DesktopAction],
    *,
    origin_x: int = 0,
    origin_y: int = 0,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
    dry_run: bool = False,
    turbo: bool = True,
    confirm_high_risk: bool = False,
    overlay: bool = False,
    external_overlay: Any = None,
    external_pump: Any = None,
    actuator: Win32InputController | None = None,
    audit: RedactedAuditLog | None = None,
) -> dict[str, Any]:
    """Pre-flight safety check and execute validated actions through Win32InputController."""
    t0 = time.perf_counter()
    log = audit or RedactedAuditLog()

    # Pre-flight safety check: block high-risk, confirmation-flagged, or consequential
    # pointer/app/key actions BEFORE any step runs (non-interactive bridge has no prompt).
    _consequential_block_types = frozenset(
        {"click", "double_click", "right_click", "middle_click", "drag", "open_app", "press_keys"}
    )
    for action in actions:
        assessment = assess_action(action)
        should_block = (
            assessment.risk_level == "high"
            or action.requires_confirmation
            or (assessment.requires_confirmation and action.type in _consequential_block_types)
        )
        if should_block and not confirm_high_risk:
            log.record("blocked_high_risk", f"{action.type}: {assessment.reason}")
            return {
                "ok": False,
                "blocked_high_risk": True,
                "reason": assessment.reason,
                "action_type": action.type,
                "executed": [],
            }

    control = actuator.control if actuator is not None else ExecutionControl()
    glide_sec = 0.04 if turbo else 0.14
    act = actuator or Win32InputController(
        dry_run=dry_run,
        control=control,
        use_virtual_screen=True,
        redact_logs=True,
        default_glide_sec=glide_sec,
    )
    action_delay_sec = 0.03 if turbo else 0.12

    tk_root = None
    ptr_overlay = external_overlay
    owns_overlay = False
    if ptr_overlay is None and overlay and not dry_run and sys.platform == "win32":
        try:
            import tkinter as tk

            from .ui.pointer_overlay import PointerOverlay

            tk_root = tk.Tk()
            tk_root.withdraw()
            ptr_overlay = PointerOverlay(tk_root)
            owns_overlay = True
            tk_root.update_idletasks()
            tk_root.update()
        except Exception as exc:
            log.record("overlay_error", str(exc))
            if tk_root is not None:
                try:
                    tk_root.destroy()
                except Exception:
                    pass
                tk_root = None
            ptr_overlay = None

    executed: list[str] = []
    override_or_abort = False
    abort_reason = ""
    last_cursor_pos: tuple[int, int] | None = None

    def _pump_overlay() -> None:
        if external_pump is not None:
            try:
                external_pump()
            except Exception:
                pass
            return
        if tk_root is not None:
            try:
                tk_root.update_idletasks()
                tk_root.update()
            except Exception:
                pass

    current_label = [""]
    prev_move_cb = getattr(act, "on_move_step", None)
    prev_click_cb = getattr(act, "on_click", None)
    if ptr_overlay is not None:
        def _on_step(x: int, y: int) -> None:
            ptr_overlay.show_agent_cursor(x, y, label=current_label[0])
            _pump_overlay()

        def _on_click(x: int, y: int) -> None:
            ptr_overlay.pulse_click(x, y)
            _pump_overlay()

        act.on_move_step = _on_step
        act.on_click = _on_click
        try:
            cx0, cy0 = act.get_cursor_pos()
            ptr_overlay.show_agent_cursor(cx0, cy0)
            _pump_overlay()
        except Exception:
            pass

    try:
        for idx, action in enumerate(actions):
            if not dry_run and is_escape_pressed():
                control.stop("Escape key pressed.")
                override_or_abort = True
                abort_reason = "Escape key pressed."
                log.record("abort", abort_reason)
                break
            if control.stopped:
                override_or_abort = True
                abort_reason = control.override_reason or "Stopped by user."
                log.record("abort", abort_reason)
                break
            if last_cursor_pos is not None and not dry_run:
                if control.check_physical_mouse_override(
                    last_cursor_pos,
                    act.get_cursor_pos(),
                    threshold_px=act.override_threshold_px,
                ):
                    override_or_abort = True
                    abort_reason = control.override_reason or "Physical mouse override detected."
                    log.record("override", abort_reason)
                    break

            sx: int | None = None
            sy: int | None = None
            if action.x is not None and action.y is not None:
                sx, sy = _map_point(action.x, action.y, origin_x, origin_y, scale_x, scale_y)

            # Enforce foreground window focus before keyboard input whenever target_window is set.
            if action.target_window and action.type in ("type_text", "press_keys") and not dry_run:
                focused = focus_window(action.target_window)
                active_title = get_active_window_title()
                if focused is None or action.target_window.strip().lower() not in active_title.lower():
                    abort_reason = (
                        f"Refused to send {action.type}: active window '{active_title}' "
                        f"does not match target_window '{action.target_window}'."
                    )
                    log.record("window_focus_failed", abort_reason)
                    return {
                        "ok": False,
                        "window_focus_failed": True,
                        "reason": abort_reason,
                        "executed": executed,
                        "actuator_history": [redact_sensitive_text(h) for h in act.history],
                        "elapsed_ms": int(round((time.perf_counter() - t0) * 1000)),
                        "override_or_abort": False,
                    }

            label = _format_action_label(action)
            try:
                if action.type == "move":
                    if sx is None or sy is None:
                        raise ValueError("Action 'move' requires x and y.")
                    current_label[0] = label
                    last_cursor_pos = act.move_cursor(sx, sy)
                    executed.append(f"move({sx},{sy})")

                elif action.type == "click":
                    if sx is None or sy is None:
                        raise ValueError("Action 'click' requires x and y.")
                    current_label[0] = label
                    act.click(sx, sy)
                    last_cursor_pos = act.get_cursor_pos()
                    executed.append(f"click({sx},{sy})")

                elif action.type == "double_click":
                    if sx is None or sy is None:
                        raise ValueError("Action 'double_click' requires x and y.")
                    current_label[0] = label
                    act.double_click(sx, sy)
                    last_cursor_pos = act.get_cursor_pos()
                    executed.append(f"double_click({sx},{sy})")

                elif action.type == "right_click":
                    if sx is None or sy is None:
                        raise ValueError("Action 'right_click' requires x and y.")
                    current_label[0] = label
                    act.right_click(sx, sy)
                    last_cursor_pos = act.get_cursor_pos()
                    executed.append(f"right_click({sx},{sy})")

                elif action.type == "middle_click":
                    if sx is None or sy is None:
                        raise ValueError("Action 'middle_click' requires x and y.")
                    current_label[0] = label
                    act.middle_click(sx, sy)
                    last_cursor_pos = act.get_cursor_pos()
                    executed.append(f"middle_click({sx},{sy})")

                elif action.type == "drag":
                    if sx is None or sy is None or action.end_x is None or action.end_y is None:
                        raise ValueError("Action 'drag' requires x, y, end_x, and end_y.")
                    ex, ey = _map_point(action.end_x, action.end_y, origin_x, origin_y, scale_x, scale_y)
                    current_label[0] = label
                    act.drag(sx, sy, ex, ey)
                    last_cursor_pos = act.get_cursor_pos()
                    executed.append(f"drag({sx},{sy}->{ex},{ey})")

                elif action.type == "scroll":
                    delta = int(action.scroll_delta if action.scroll_delta is not None else -360)
                    if ptr_overlay is not None and sx is not None and sy is not None:
                        ptr_overlay.show_pointer(sx, sy, label=label, duration_ms=800)
                        _pump_overlay()
                    act.scroll(delta, x=sx, y=sy)
                    if sx is not None and sy is not None:
                        last_cursor_pos = act.get_cursor_pos()
                    executed.append(f"scroll({delta})")

                elif action.type == "type_text":
                    text = action.text or ""
                    act.type_text(text)
                    executed.append(f"type_text({redact_sensitive_text(text)!r})")

                elif action.type == "press_keys":
                    if not action.keys:
                        raise ValueError("Action 'press_keys' requires non-empty keys.")
                    act.press_keys(action.keys)
                    executed.append(f"press_keys({'+'.join(action.keys)})")

                elif action.type == "open_app":
                    if not action.app_name:
                        raise ValueError("Action 'open_app' requires app_name.")
                    try:
                        act.open_app(action.app_name)
                    except InterruptedError:
                        raise
                    except OSError as exc:
                        # Stop before follow-up typing or clicks can reach the wrong window.
                        override_or_abort = True
                        app = redact_sensitive_text(action.app_name)
                        abort_reason = f"Could not open {app}. {exc.strerror or 'Check the app name and installation.'}"
                        log.record("error", abort_reason)
                        break
                    executed.append(f"open_app({redact_sensitive_text(action.app_name)})")

                elif action.type == "highlight":
                    if action.box is not None:
                        bx1, by1 = _map_point(action.box[0], action.box[1], origin_x, origin_y, scale_x, scale_y)
                        bx2, by2 = _map_point(action.box[2], action.box[3], origin_x, origin_y, scale_x, scale_y)
                        if ptr_overlay is not None:
                            ptr_overlay.show_box((bx1, by1, bx2, by2), label=label, duration_ms=1000)
                            _pump_overlay()
                        executed.append(f"highlight({bx1},{by1},{bx2},{by2})")
                    elif sx is not None and sy is not None:
                        if ptr_overlay is not None:
                            ptr_overlay.show_pointer(sx, sy, label=label, duration_ms=1000)
                            _pump_overlay()
                        executed.append(f"highlight({sx},{sy})")
                    else:
                        executed.append("highlight")
                    if ptr_overlay is not None and not dry_run:
                        time.sleep(max(0.05, min((action.duration_ms or 350) / 1000.0, 2.0)))

                elif action.type == "wait":
                    ms = max(0, int(action.duration_ms or 250))
                    if not dry_run and ms > 0:
                        time.sleep(min(ms / 1000.0, 10.0))
                    executed.append(f"wait({ms}ms)")

                elif action.type == "speak":
                    executed.append(f"speak({redact_sensitive_text(action.text or '')!r})")

                elif action.type == "done":
                    executed.append("done")
                    log.record("action", executed[-1])
                    break

                log.record("action", executed[-1])
            except InterruptedError as exc:
                override_or_abort = True
                abort_reason = str(exc)
                log.record("override", abort_reason)
                break

            if not dry_run and idx < len(actions) - 1 and action_delay_sec > 0:
                time.sleep(action_delay_sec)
    finally:
        act.on_move_step = prev_move_cb
        act.on_click = prev_click_cb
        if owns_overlay and ptr_overlay is not None:
            try:
                if not dry_run:
                    time.sleep(0.35)  # let the user see where the agent finished
                    _pump_overlay()
                ptr_overlay.clear()
            except Exception:
                pass
        if tk_root is not None:
            try:
                tk_root.destroy()
            except Exception:
                pass

    elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
    result: dict[str, Any] = {
        "ok": not override_or_abort,
        "executed": executed,
        "actuator_history": [redact_sensitive_text(h) for h in act.history],
        "elapsed_ms": elapsed_ms,
        "override_or_abort": override_or_abort,
    }
    if abort_reason:
        result["reason"] = abort_reason
    return result


def cleanup_frames(frames_dir: Path) -> int:
    """Delete retained frame_*.png files and som_marks.json; return count removed."""
    removed = 0
    if frames_dir.exists():
        for frame in frames_dir.glob("frame_*.png"):
            try:
                frame.unlink()
                removed += 1
            except OSError:
                pass
    som_file = frames_dir.parent / "som_marks.json"
    if som_file.is_file():
        try:
            som_file.unlink()
        except OSError:
            pass
    return removed
