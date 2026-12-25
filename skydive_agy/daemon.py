"""Persistent localhost AgentOS daemon keeping PointerOverlay and Warm UIA alive.

Security & safety guarantees:
- Binds strictly to `127.0.0.1` (never exposed to LAN/internet).
- Per-session random bearer token written to `.runtime/daemon.json`, checked via
  `hmac.compare_digest()` on every request; deleted cleanly on shutdown.
- All UI/overlay calls are marshaled onto the Tk main thread via a `queue.Queue`
  drained every 16 ms (never calls Tk from socket worker threads).
- Reuses `execute_actions()` so pre-flight high-risk confirmation blocking and
  `RedactedAuditLog` apply identically over IPC.
"""

from __future__ import annotations

import hmac
import json
import os
import queue
import secrets
import socket
import socketserver
import sys
import threading
import time
from pathlib import Path
from typing import Any

from .audit import RedactedAuditLog
from .config import AssistantConfig
from .direct_bridge import (
    cleanup_frames,
    execute_actions,
    find_windows,
    focus_window,
    observe_desktop,
    parse_action_list,
)
from .dual_agent import parse_instant_command
from .models import DesktopAction
from .safety import redact_sensitive_text
from .som import lookup_som_mark
from .uia_win32 import PersistentUiaWorker, pick_best_element, query_window_elements_fast


def _default_state_path() -> Path:
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        return Path(local_app) / "Skydive-AGY" / "daemon.json"
    return AssistantConfig().runtime_dir / "daemon.json"


DEFAULT_STATE_PATH = _default_state_path()


class _OverlayProxy:
    """Thread-safe proxy queuing overlay calls onto the Tk main thread."""

    def __init__(self, ui_queue: queue.Queue[tuple[str, tuple[Any, ...]]]) -> None:
        self._q = ui_queue

    def show_agent_cursor(self, x: int, y: int, label: str = "", duration_ms: int = 1600) -> None:
        self._q.put(("show_agent_cursor", (int(x), int(y), str(label), int(duration_ms))))

    def pulse_click(self, x: int, y: int) -> None:
        self._q.put(("pulse_click", (int(x), int(y))))

    def show_box(self, box: tuple[int, int, int, int], label: str = "", duration_ms: int = 2400) -> None:
        self._q.put(("show_box", (box, str(label), int(duration_ms))))

    def show_pointer(self, x: int, y: int, label: str = "", duration_ms: int = 1600) -> None:
        self._q.put(("show_agent_cursor", (int(x), int(y), str(label), int(duration_ms))))

    def clear(self) -> None:
        self._q.put(("clear", ()))


class _JsonLineTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address: tuple[str, int], daemon_obj: DesktopDaemon) -> None:
        self.daemon_obj = daemon_obj
        super().__init__(server_address, _JsonLineHandler)


class _JsonLineHandler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        self.request.settimeout(30.0)
        try:
            raw_line = self.rfile.readline(4 * 1024 * 1024)
            if not raw_line:
                return
            req = json.loads(raw_line.decode("utf-8"))
            if not isinstance(req, dict):
                resp: dict[str, Any] = {"ok": False, "error": "Request must be a JSON object."}
            else:
                resp = self.server.daemon_obj.handle_request(req)  # type: ignore[attr-defined]
        except Exception as exc:
            resp = {"ok": False, "error": redact_sensitive_text(str(exc))}
        try:
            self.wfile.write((json.dumps(resp, ensure_ascii=False) + "\n").encode("utf-8"))
            self.wfile.flush()
        except OSError:
            pass


class DesktopDaemon:
    """Owns persistent Violet AI Cursor overlay, warm UIA worker, and audit log."""

    def __init__(
        self,
        *,
        state_path: Path | None = None,
        frames_dir: Path | None = None,
        port: int = 0,
        headless: bool = False,
    ) -> None:
        cfg = AssistantConfig()
        self.state_path = Path(state_path) if state_path else DEFAULT_STATE_PATH
        self.frames_dir = Path(frames_dir) if frames_dir else cfg.frames_dir
        self.som_path = self.frames_dir.parent / "som_marks.json"
        self.port = int(port)
        self.headless = headless or sys.platform != "win32"
        self.token = secrets.token_hex(24)
        self.audit = RedactedAuditLog()
        self.uia_worker = PersistentUiaWorker()
        self._act_lock = threading.Lock()
        self._ui_queue: queue.Queue[tuple[str, tuple[Any, ...]]] = queue.Queue()
        self._overlay_proxy = _OverlayProxy(self._ui_queue) if not self.headless else None
        self._stop_evt = threading.Event()
        self._server: _JsonLineTCPServer | None = None
        self._server_thread: threading.Thread | None = None
        self._started_at = time.time()
        self._last_uia_backend = "unknown"

    @property
    def bound_port(self) -> int:
        if self._server is None:
            return 0
        return int(self._server.server_address[1])

    def _write_state(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "host": "127.0.0.1",
            "port": self.bound_port,
            "token": self.token,
            "pid": os.getpid(),
            "headless": self.headless,
            "started_at": self._started_at,
        }
        self.state_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _remove_state(self) -> None:
        try:
            if not self.state_path.is_file():
                return
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
            if int(raw.get("pid", -1)) == os.getpid():
                self.state_path.unlink()
        except OSError:
            pass
        except Exception:
            pass

    def handle_request(self, req: dict[str, Any]) -> dict[str, Any]:
        provided = str(req.get("token", "")).encode("utf-8", errors="ignore")
        if not hmac.compare_digest(provided, self.token.encode("utf-8")):
            return {"ok": False, "error": "Unauthorized daemon token."}

        op = str(req.get("op", "")).strip()
        params = req.get("params") if isinstance(req.get("params"), dict) else {}

        try:
            if op == "ping":
                return {
                    "ok": True,
                    "pid": os.getpid(),
                    "port": self.bound_port,
                    "headless": self.headless,
                    "uptime_sec": round(time.time() - self._started_at, 2),
                    "uia_backend": self._last_uia_backend,
                }

            if op == "windows":
                rows = [
                    w.to_dict()
                    for w in find_windows(
                        title_substring=params.get("filter"),
                        include_minimized=bool(params.get("include_minimized", False)),
                    )
                ]
                return {"ok": True, "windows": rows}

            if op == "shutdown":
                self._stop_evt.set()
                threading.Thread(target=self._shutdown_server_async, daemon=True).start()
                return {"ok": True, "stopping": True}

            # Serialize desktop-mutating & UIA/SoM operations so concurrent requests cannot interleave.
            with self._act_lock:
                if op == "focus":
                    win = focus_window(str(params.get("window", "")))
                    if win is None:
                        return {"ok": False, "error": f"No visible window matching '{params.get('window', '')}'."}
                    return {"ok": True, "window": win.to_dict()}

                if op == "observe":
                    out_raw = params.get("out")
                    som_limit = max(1, min(int(params.get("som_limit", 60)), 150))
                    meta = observe_desktop(
                        self.frames_dir,
                        window_title=params.get("window"),
                        primary_only=bool(params.get("primary", False)),
                        max_width=params.get("max_width"),
                        out_path=Path(out_raw) if out_raw else None,
                        som=bool(params.get("som", False)),
                        som_limit=som_limit,
                        uia_worker=self.uia_worker,
                    )
                    return {"ok": True, **meta}

                if op == "tree":
                    limit = max(1, min(int(params.get("limit", 60)), 250))
                    win_meta, elements, backend, elapsed_ms = query_window_elements_fast(
                        str(params.get("window", "")),
                        name_filter=params.get("filter"),
                        limit=limit,
                        worker=self.uia_worker,
                        focus=bool(params.get("focus", True)),
                    )
                    self._last_uia_backend = backend
                    return {
                        "ok": True,
                        "window": win_meta,
                        "backend": backend,
                        "uia_ms": elapsed_ms,
                        "count": len(elements),
                        "elements": [e.to_dict() for e in elements],
                    }

                if op == "click_text":
                    text = str(params.get("text", ""))
                    window = str(params.get("window", ""))
                    win_meta, elements, backend, elapsed_ms = query_window_elements_fast(
                        window,
                        name_filter=text,
                        limit=40,
                        worker=self.uia_worker,
                    )
                    self._last_uia_backend = backend
                    best = pick_best_element(elements, text)
                    if best is None:
                        return {
                            "ok": False,
                            "window": win_meta,
                            "backend": backend,
                            "uia_ms": elapsed_ms,
                            "error": f"No UI Automation element matching '{text}' in '{window}'.",
                        }
                    click_type = (
                        "double_click"
                        if params.get("double")
                        else ("right_click" if params.get("right") else "click")
                    )
                    action = DesktopAction(type=click_type, x=best.x, y=best.y, label=best.name)
                    use_overlay = bool(params.get("overlay", True)) and self._overlay_proxy is not None
                    res = execute_actions(
                        [action],
                        dry_run=bool(params.get("dry_run", False)),
                        confirm_high_risk=bool(params.get("confirm_high_risk", False)),
                        overlay=use_overlay,
                        external_overlay=self._overlay_proxy if use_overlay else None,
                        audit=self.audit,
                    )
                    return {"matched_element": best.to_dict(), "backend": backend, "uia_ms": elapsed_ms, **res}

                if op == "click_mark":
                    mark_id = int(params.get("mark_id", 0))
                    mark = lookup_som_mark(self.som_path, mark_id)
                    if mark is None:
                        return {"ok": False, "error": f"Mark #{mark_id} not found in {self.som_path.name}."}
                    click_type = (
                        "double_click"
                        if params.get("double")
                        else ("right_click" if params.get("right") else "click")
                    )
                    action = DesktopAction(type=click_type, x=mark.screen_x, y=mark.screen_y, label=f"#{mark.mark_id} {mark.name}")
                    use_overlay = bool(params.get("overlay", True)) and self._overlay_proxy is not None
                    res = execute_actions(
                        [action],
                        dry_run=bool(params.get("dry_run", False)),
                        confirm_high_risk=bool(params.get("confirm_high_risk", False)),
                        overlay=use_overlay,
                        external_overlay=self._overlay_proxy if use_overlay else None,
                        audit=self.audit,
                    )
                    return {"matched_mark": mark.to_dict(), **res}

                if op == "act":
                    raw = params.get("actions")
                    actions = parse_action_list(raw if raw is not None else "[]")
                    use_overlay = bool(params.get("overlay", True)) and self._overlay_proxy is not None
                    return execute_actions(
                        actions,
                        origin_x=int(params.get("origin_x", 0)),
                        origin_y=int(params.get("origin_y", 0)),
                        scale_x=float(params.get("scale_x", 1.0)),
                        scale_y=float(params.get("scale_y", 1.0)),
                        dry_run=bool(params.get("dry_run", False)),
                        turbo=bool(params.get("turbo", True)),
                        confirm_high_risk=bool(params.get("confirm_high_risk", False)),
                        overlay=use_overlay,
                        external_overlay=self._overlay_proxy if use_overlay else None,
                        audit=self.audit,
                    )

                if op == "reflex":
                    text = str(params.get("text", ""))
                    action = parse_instant_command(text)
                    if action is None:
                        return {"ok": False, "matched": False, "error": f"No instant reflex match for {text!r}."}
                    use_overlay = bool(params.get("overlay", True)) and self._overlay_proxy is not None
                    res = execute_actions(
                        [action],
                        dry_run=bool(params.get("dry_run", False)),
                        overlay=use_overlay,
                        external_overlay=self._overlay_proxy if use_overlay else None,
                        audit=self.audit,
                    )
                    return {"matched": True, **res}

                if op == "cleanup":
                    removed = cleanup_frames(self.frames_dir)
                    remaining = len(list(self.frames_dir.glob("frame_*.png"))) if self.frames_dir.exists() else 0
                    return {"ok": True, "removed": removed, "remaining_frames": remaining}

            return {"ok": False, "error": f"Unknown daemon op: {op!r}"}
        except Exception as exc:
            return {"ok": False, "error": redact_sensitive_text(str(exc))}

    def _shutdown_server_async(self) -> None:
        time.sleep(0.05)
        srv = self._server
        if srv is not None:
            try:
                srv.shutdown()
            except Exception:
                pass

    def start_background(self) -> int:
        """Start the TCP listener in a background thread and write state file."""
        self._stop_evt.clear()
        self._server = _JsonLineTCPServer(("127.0.0.1", self.port), self)
        self._write_state()
        self._server_thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._server_thread.start()
        return self.bound_port

    def stop(self) -> None:
        self._stop_evt.set()
        if self._server is not None:
            try:
                self._server.shutdown()
                self._server.server_close()
            except Exception:
                pass
            self._server = None
        if self._server_thread is not None:
            self._server_thread.join(timeout=1.5)
            self._server_thread = None
        self.uia_worker.close()
        self._remove_state()

    def serve_forever(self) -> int:
        """Run server + optional persistent Tk PointerOverlay on the current thread."""
        self.start_background()
        try:
            if self.headless:
                while not self._stop_evt.is_set():
                    time.sleep(0.1)
            else:
                import tkinter as tk

                from .screen import ensure_dpi_aware
                from .ui.pointer_overlay import PointerOverlay

                ensure_dpi_aware()
                root = tk.Tk()
                root.withdraw()
                overlay = PointerOverlay(root)

                def _drain() -> None:
                    try:
                        while True:
                            cmd, args = self._ui_queue.get_nowait()
                            try:
                                if cmd == "show_agent_cursor":
                                    overlay.show_agent_cursor(*args)
                                elif cmd == "pulse_click":
                                    overlay.pulse_click(*args)
                                elif cmd == "show_box":
                                    overlay.show_box(*args)
                                elif cmd == "clear":
                                    overlay.clear()
                            except Exception:
                                pass
                    except queue.Empty:
                        pass
                    if self._stop_evt.is_set():
                        try:
                            overlay.destroy()
                        except Exception:
                            pass
                        try:
                            root.destroy()
                        except Exception:
                            pass
                        return
                    root.after(16, _drain)

                root.after(16, _drain)
                root.mainloop()
        finally:
            self.stop()
        return 0


def send_daemon_request(
    state_path: Path | None = None,
    op: str = "ping",
    params: dict[str, Any] | None = None,
    timeout_sec: float = 15.0,
) -> dict[str, Any] | None:
    """Send a single authenticated JSON-line request to the running daemon, or None if unavailable."""
    path = Path(state_path) if state_path else DEFAULT_STATE_PATH
    if not path.is_file():
        return None
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
        host = str(state.get("host", "127.0.0.1"))
        if host not in {"127.0.0.1", "::1"}:
            return None
        port = int(state["port"])
        token = str(state["token"])
    except Exception:
        return None

    payload = json.dumps({"token": token, "op": op, "params": params or {}}, ensure_ascii=False) + "\n"
    try:
        sock = socket.create_connection((host, port), timeout=1.5)
    except OSError:
        return None
    try:
        with sock:
            sock.settimeout(timeout_sec)
            sock.sendall(payload.encode("utf-8"))
            chunks: list[bytes] = []
            while True:
                data = sock.recv(65536)
                if not data:
                    break
                chunks.append(data)
                if b"\n" in data:
                    break
        raw = b"".join(chunks).decode("utf-8", errors="replace").strip()
        if not raw:
            return {"ok": False, "timeout": True, "error": "Daemon closed connection without response (not replayed)."}
        return json.loads(raw)
    except socket.timeout:
        return {"ok": False, "timeout": True, "error": f"Daemon timed out after {timeout_sec}s (not replayed)."}
    except OSError:
        return None
    except Exception:
        return None


def main() -> int:
    daemon = DesktopDaemon()
    return daemon.serve_forever()


if __name__ == "__main__":
    raise SystemExit(main())
