"""Direct CLI bridge for driving Skydive-AGY locally without nested `agy.exe` calls."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from skydive_agy.config import AssistantConfig
from skydive_agy.daemon import DEFAULT_STATE_PATH, send_daemon_request
from skydive_agy.direct_bridge import (
    cleanup_frames,
    execute_actions,
    find_windows,
    focus_window,
    observe_desktop,
    parse_action_list,
)
from skydive_agy.dual_agent import parse_instant_command
from skydive_agy.models import DesktopAction
from skydive_agy.safety import redact_sensitive_text
from skydive_agy.som import lookup_som_mark
from skydive_agy.uia_win32 import pick_best_element, query_window_elements_fast


def _print_json(payload: dict | list) -> None:
    print(json.dumps(payload, ensure_ascii=False))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Direct local desktop-control bridge reusing skydive_agy (no MCP, no nested agy.exe)."
    )
    parser.add_argument("--no-daemon", action="store_true", help="Bypass the persistent AgentOS daemon.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_dm = sub.add_parser("daemon", help="Manage the persistent AgentOS daemon (warm UIA + AI cursor).")
    p_dm.add_argument("action", choices=["start", "stop", "status"])

    p_win = sub.add_parser("windows", help="List visible top-level windows.")
    p_win.add_argument("--filter", default=None, help="Case-insensitive title substring filter.")
    p_win.add_argument("--include-minimized", action="store_true")

    p_foc = sub.add_parser("focus", help="Restore and focus a matching window.")
    p_foc.add_argument("--window", required=True, help="Window title or substring.")

    p_obs = sub.add_parser("observe", help="Capture a window crop or virtual desktop PNG.")
    p_obs.add_argument("--window", default=None, help="Focus and crop only this matching window.")
    p_obs.add_argument("--primary", action="store_true", help="Capture primary monitor only.")
    p_obs.add_argument("--max-width", type=int, default=None, help="Optional proportional resize width.")
    p_obs.add_argument("--out", default=None, help="Optional explicit output PNG path.")
    p_obs.add_argument("--som", action="store_true", help="Overlay numbered Set-of-Marks badges and save registry.")
    p_obs.add_argument("--som-limit", type=int, default=60)

    p_act = sub.add_parser("act", help="Safety-check and execute a JSON action or batch.")
    p_act.add_argument("--json", dest="json_input", required=True, help="Action JSON string, or '-' to read stdin.")
    p_act.add_argument("--origin-x", type=int, default=0)
    p_act.add_argument("--origin-y", type=int, default=0)
    p_act.add_argument("--scale-x", type=float, default=1.0)
    p_act.add_argument("--scale-y", type=float, default=1.0)
    p_act.add_argument("--overlay", action="store_true", default=True, help="Show the violet AI-agent cursor overlay (default ON).")
    p_act.add_argument("--no-overlay", dest="overlay", action="store_false", help="Disable the AI-agent cursor overlay.")
    p_act.add_argument("--dry-run", action="store_true", help="Validate and log without injecting real OS input.")
    p_act.add_argument("--no-turbo", action="store_true", help="Use standard pacing instead of turbo glide.")
    p_act.add_argument("--confirm-high-risk", action="store_true", help="Allow high-risk actions after explicit user approval.")

    p_ref = sub.add_parser("reflex", help="Parse and execute an instant command via parse_instant_command().")
    p_ref.add_argument("text", help="Natural shorthand command (e.g. 'open calc', 'type hello', 'scroll down').")
    p_ref.add_argument("--dry-run", action="store_true")
    p_ref.add_argument("--overlay", action="store_true", default=True)
    p_ref.add_argument("--no-overlay", dest="overlay", action="store_false")

    p_tree = sub.add_parser("tree", help="Query visible UI Automation elements in a window (no screenshot needed).")
    p_tree.add_argument("--window", required=True, help="Window title or substring.")
    p_tree.add_argument("--filter", default=None, help="Optional case-insensitive element name filter.")
    p_tree.add_argument("--limit", type=int, default=60, help="Maximum elements to return.")
    p_tree.add_argument("--no-focus", action="store_true", help="Do not bring the window to the foreground.")

    p_ct = sub.add_parser("click-text", help="Find a UI element by text via UI Automation and click it directly (no screenshot).")
    p_ct.add_argument("text", help="Element name or substring (e.g. 'Seven', 'Assignments and Contents').")
    p_ct.add_argument("--window", required=True, help="Window title or substring.")
    p_ct.add_argument("--double", action="store_true", help="Double-click instead of single click.")
    p_ct.add_argument("--right", action="store_true", help="Right-click instead of single click.")
    p_ct.add_argument("--overlay", action="store_true", default=True)
    p_ct.add_argument("--no-overlay", dest="overlay", action="store_false")
    p_ct.add_argument("--dry-run", action="store_true")
    p_ct.add_argument("--confirm-high-risk", action="store_true")

    p_cm = sub.add_parser("click-mark", help="Click a numbered Set-of-Marks badge saved by `observe --som`.")
    p_cm.add_argument("mark_id", type=int, help="Numeric badge ID from the last SoM capture.")
    p_cm.add_argument("--double", action="store_true")
    p_cm.add_argument("--right", action="store_true")
    p_cm.add_argument("--overlay", action="store_true", default=True)
    p_cm.add_argument("--no-overlay", dest="overlay", action="store_false")
    p_cm.add_argument("--dry-run", action="store_true")
    p_cm.add_argument("--confirm-high-risk", action="store_true")

    sub.add_parser("cleanup", help="Delete retained frame_*.png files under runtime/frames.")
    return parser


def _handle_daemon_cmd(action: str) -> int:
    if action == "status":
        resp = send_daemon_request(DEFAULT_STATE_PATH, "ping", timeout_sec=2.0)
        if resp is None:
            _print_json({"ok": True, "running": False})
            return 0
        _print_json({"ok": True, "running": True, **resp})
        return 0

    if action == "stop":
        resp = send_daemon_request(DEFAULT_STATE_PATH, "shutdown", timeout_sec=3.0)
        if resp is None:
            _print_json({"ok": True, "running": False, "stopped": False})
            return 0
        _print_json({"ok": True, "stopped": True, **resp})
        return 0

    # start
    existing = send_daemon_request(DEFAULT_STATE_PATH, "ping", timeout_sec=1.5)
    if existing and existing.get("ok"):
        _print_json({"ok": True, "already_running": True, **existing})
        return 0

    creationflags = 0
    if sys.platform == "win32":
        creationflags = (
            getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
            | getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        )
    repo_root = Path(__file__).resolve().parent
    subprocess.Popen(
        [sys.executable, "-m", "skydive_agy.daemon"],
        cwd=str(repo_root),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=creationflags,
        close_fds=True,
    )
    deadline = time.time() + 6.0
    while time.time() < deadline:
        resp = send_daemon_request(DEFAULT_STATE_PATH, "ping", timeout_sec=1.0)
        if resp and resp.get("ok"):
            _print_json({"ok": True, "started": True, **resp})
            return 0
        time.sleep(0.15)
    _print_json({"ok": False, "error": "Daemon did not respond within 6 seconds."})
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = AssistantConfig()
    frames_dir = cfg.frames_dir
    som_path = cfg.runtime_dir / "som_marks.json"

    try:
        if args.command == "daemon":
            return _handle_daemon_cmd(args.action)

        # Transparently forward to the persistent daemon when running (sub-5ms IPC, live AI cursor).
        if not args.no_daemon:
            daemon_op: str | None = None
            daemon_params: dict = {}
            if args.command == "windows":
                daemon_op = "windows"
                daemon_params = {"filter": args.filter, "include_minimized": args.include_minimized}
            elif args.command == "focus":
                daemon_op = "focus"
                daemon_params = {"window": args.window}
            elif args.command == "observe":
                daemon_op = "observe"
                daemon_params = {
                    "window": args.window,
                    "primary": args.primary,
                    "max_width": args.max_width,
                    "out": args.out,
                    "som": args.som,
                    "som_limit": args.som_limit,
                }
            elif args.command == "act":
                raw_json = sys.stdin.read() if args.json_input == "-" else args.json_input
                daemon_op = "act"
                daemon_params = {
                    "actions": raw_json,
                    "origin_x": args.origin_x,
                    "origin_y": args.origin_y,
                    "scale_x": args.scale_x,
                    "scale_y": args.scale_y,
                    "dry_run": args.dry_run,
                    "turbo": not args.no_turbo,
                    "confirm_high_risk": args.confirm_high_risk,
                    "overlay": args.overlay,
                }
            elif args.command == "reflex":
                daemon_op = "reflex"
                daemon_params = {"text": args.text, "dry_run": args.dry_run, "overlay": args.overlay}
            elif args.command == "tree":
                daemon_op = "tree"
                daemon_params = {
                    "window": args.window,
                    "filter": args.filter,
                    "limit": args.limit,
                    "focus": not args.no_focus,
                }
            elif args.command == "click-text":
                daemon_op = "click_text"
                daemon_params = {
                    "text": args.text,
                    "window": args.window,
                    "double": args.double,
                    "right": args.right,
                    "overlay": args.overlay,
                    "dry_run": args.dry_run,
                    "confirm_high_risk": args.confirm_high_risk,
                }
            elif args.command == "click-mark":
                daemon_op = "click_mark"
                daemon_params = {
                    "mark_id": args.mark_id,
                    "double": args.double,
                    "right": args.right,
                    "overlay": args.overlay,
                    "dry_run": args.dry_run,
                    "confirm_high_risk": args.confirm_high_risk,
                }
            elif args.command == "cleanup":
                daemon_op = "cleanup"

            if daemon_op is not None:
                resp = send_daemon_request(DEFAULT_STATE_PATH, daemon_op, daemon_params, timeout_sec=30.0)
                if resp is not None:
                    _print_json(resp)
                    return 0 if resp.get("ok") else (2 if resp.get("blocked_high_risk") else 1)

        # In-process fallback (daemon not running or --no-daemon passed)
        if args.command == "windows":
            rows = [
                w.to_dict()
                for w in find_windows(title_substring=args.filter, include_minimized=args.include_minimized)
            ]
            _print_json({"ok": True, "windows": rows})
            return 0

        if args.command == "focus":
            match = focus_window(args.window)
            if match is None:
                _print_json({"ok": False, "error": f"No visible window matching '{args.window}'."})
                return 1
            _print_json({"ok": True, "window": match.to_dict()})
            return 0

        if args.command == "observe":
            meta = observe_desktop(
                frames_dir,
                window_title=args.window,
                primary_only=args.primary,
                max_width=args.max_width,
                out_path=Path(args.out) if args.out else None,
                som=args.som,
                som_limit=args.som_limit,
            )
            _print_json({"ok": True, **meta})
            return 0

        if args.command == "act":
            raw_json = sys.stdin.read() if args.json_input == "-" else args.json_input
            actions = parse_action_list(raw_json)
            result = execute_actions(
                actions,
                origin_x=args.origin_x,
                origin_y=args.origin_y,
                scale_x=args.scale_x,
                scale_y=args.scale_y,
                dry_run=args.dry_run,
                turbo=not args.no_turbo,
                confirm_high_risk=args.confirm_high_risk,
                overlay=args.overlay,
            )
            _print_json(result)
            return 0 if result.get("ok") else 2

        if args.command == "reflex":
            action = parse_instant_command(args.text)
            if action is None:
                _print_json({"ok": False, "matched": False, "error": f"No instant reflex match for {args.text!r}."})
                return 1
            result = execute_actions(
                [action],
                dry_run=args.dry_run,
                overlay=args.overlay,
            )
            _print_json({"matched": True, **result})
            return 0 if result.get("ok") else 2

        if args.command == "tree":
            win_meta, elements, backend, uia_ms = query_window_elements_fast(
                args.window,
                name_filter=args.filter,
                limit=args.limit,
                focus=not args.no_focus,
            )
            _print_json(
                {
                    "ok": True,
                    "window": win_meta,
                    "backend": backend,
                    "uia_ms": uia_ms,
                    "count": len(elements),
                    "elements": [e.to_dict() for e in elements],
                }
            )
            return 0

        if args.command == "click-text":
            win_meta, elements, backend, uia_ms = query_window_elements_fast(
                args.window,
                name_filter=args.text,
                limit=40,
            )
            best = pick_best_element(elements, args.text)
            if best is None:
                _print_json(
                    {
                        "ok": False,
                        "window": win_meta,
                        "backend": backend,
                        "uia_ms": uia_ms,
                        "error": f"No UI Automation element matching '{args.text}' in '{args.window}'.",
                    }
                )
                return 1
            click_type = "double_click" if args.double else ("right_click" if args.right else "click")
            action = DesktopAction(type=click_type, x=best.x, y=best.y, label=best.name)
            result = execute_actions(
                [action],
                dry_run=args.dry_run,
                confirm_high_risk=args.confirm_high_risk,
                overlay=args.overlay,
            )
            _print_json({"matched_element": best.to_dict(), "backend": backend, "uia_ms": uia_ms, **result})
            return 0 if result.get("ok") else 2

        if args.command == "click-mark":
            mark = lookup_som_mark(som_path, args.mark_id)
            if mark is None:
                _print_json({"ok": False, "error": f"Mark #{args.mark_id} not found in {som_path.name}."})
                return 1
            click_type = "double_click" if args.double else ("right_click" if args.right else "click")
            action = DesktopAction(type=click_type, x=mark.screen_x, y=mark.screen_y, label=f"#{mark.mark_id} {mark.name}")
            result = execute_actions(
                [action],
                dry_run=args.dry_run,
                confirm_high_risk=args.confirm_high_risk,
                overlay=args.overlay,
            )
            _print_json({"matched_mark": mark.to_dict(), **result})
            return 0 if result.get("ok") else 2

        if args.command == "cleanup":
            removed = cleanup_frames(frames_dir)
            remaining = len(list(frames_dir.glob("frame_*.png"))) if frames_dir.exists() else 0
            _print_json({"ok": True, "removed": removed, "remaining_frames": remaining})
            return 0

    except Exception as exc:
        _print_json({"ok": False, "error": redact_sensitive_text(str(exc))})
        return 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
