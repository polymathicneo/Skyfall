"""Acceptance and regression tests for unified Win11 FloatingHUD, OverlayProxy, safety gates, and CLI wiring."""

from __future__ import annotations

import ctypes
import io
import json
import sys
import threading
import time
import tkinter as tk
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from PIL import Image

import run_gpu_live
from skydive_agy.adapters.local_openai import LocalOpenAIAdapter
from skydive_agy.config import AssistantConfig
from skydive_agy.gpu_live import (
    InMemoryFrameBuffer,
    LocalGpuRealtimeRuntime,
    is_skydive_hud_title,
)
from skydive_agy.models import DesktopAction
from skydive_agy.safety import gate_actions_with_confirmation
from skydive_agy.ui.hud import HUD_WINDOW_TITLE, FloatingHUD, OverlayProxy


class _FakeHttpResp:
    def __init__(self, payload: dict) -> None:
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> _FakeHttpResp:
        return self

    def __exit__(self, *args: object) -> None:
        return None


def _make_hud(**kwargs) -> FloatingHUD:
    defaults = {
        "on_submit": lambda _text: None,
        "on_mic": lambda: None,
        "on_pause_toggle": lambda: None,
        "on_stop": lambda: None,
        "withdraw": True,
        "register_hotkey": False,
    }
    defaults.update(kwargs)
    return FloatingHUD(**defaults)


def _walk_widgets(root: tk.Misc) -> list[tk.Misc]:
    out: list[tk.Misc] = []
    stack: list[tk.Misc] = [root]
    while stack:
        cur = stack.pop()
        out.append(cur)
        stack.extend(cur.winfo_children())
    return out


class TestLiveHudHybrid(unittest.TestCase):
    def test_overlay_proxy_marshals_distinct_events_without_breaking_legacy_api(self) -> None:
        hud = _make_hud()
        try:
            proxy = hud.create_overlay_proxy()
            self.assertIsInstance(proxy, OverlayProxy)

            # Enqueue from a background thread (never touching Tk directly off-thread)
            def _bg_worker() -> None:
                proxy.show_agent_cursor(180, 210, "Click Seven", duration_ms=1200)
                proxy.pulse_click(180, 210)
                proxy.show_pointer(90, 110, "Look", duration_ms=900)
                proxy.show_box((10, 20, 120, 80), "Box", risk=True, duration_ms=900)
                proxy.show_arrow(10, 10, 90, 90, "Drag", duration_ms=900)
                proxy.show_paused_cursor(50, 60, "Paused")

            t = threading.Thread(target=_bg_worker)
            t.start()
            t.join(timeout=2.0)

            # Legacy 3-tuple / 4-tuple API must remain 100% compatible alongside OverlayProxy keys
            hud.show_pointer(40, 50, "Legacy Pointer")
            hud.show_box((5, 5, 60, 40), "Legacy Box", risk=False)
            hud.show_arrow(5, 5, 45, 45, "Legacy Arrow")
            hud.show_paused_cursor(15, 25, "Legacy Paused")

            hud.root.update()
            hud._process_events()
            hud.root.update()
            self.assertTrue(hud.pointer_overlay.canvas.find_all())

            # Agent cursor + ripple via proxy on background thread stay visible with tag "agent"
            t2 = threading.Thread(
                target=lambda: (
                    proxy.show_agent_cursor(180, 210, "Click Seven", duration_ms=1200),
                    proxy.pulse_click(180, 210),
                )
            )
            t2.start()
            t2.join(timeout=2.0)
            hud._process_events()
            hud.root.update()
            self.assertTrue(hud.pointer_overlay.canvas.find_withtag("agent"))

            proxy.clear()
            hud._process_events()
            hud.root.update()
            self.assertFalse(hud.pointer_overlay.canvas.find_all())
        finally:
            hud.close()

    def test_runtime_reuses_persistent_overlay_proxy_and_respects_no_overlay(self) -> None:
        cfg = AssistantConfig(adapter="local-vlm", local_vlm_url="http://127.0.0.1:11434/api")
        img = Image.new("RGB", (320, 200), (10, 20, 30))
        proxy = SimpleNamespace(
            show_agent_cursor=MagicMock(),
            pulse_click=MagicMock(),
            show_pointer=MagicMock(),
            show_box=MagicMock(),
            show_arrow=MagicMock(),
            show_paused_cursor=MagicMock(),
            clear=MagicMock(),
        )

        # 1. With overlay=True + overlay_proxy, executes in-process (never daemon) reusing external_overlay
        rt_on = LocalGpuRealtimeRuntime(
            config=cfg,
            adapter=LocalOpenAIAdapter(cfg),
            frame_buffer=InMemoryFrameBuffer(grab_fn=lambda: img),
            dry_run=True,
            overlay=True,
            use_som=False,
            use_daemon=True,
            overlay_proxy=proxy,
        )
        try:
            with patch("skydive_agy.gpu_live.send_daemon_request") as mock_daemon:
                with patch(
                    "skydive_agy.gpu_live.execute_actions",
                    return_value={"ok": True, "executed": ["scroll(-360)"]},
                ) as mock_exec:
                    res = rt_on.handle_command("scroll down")
            self.assertTrue(res.ok)
            mock_daemon.assert_not_called()
            self.assertIs(mock_exec.call_args.kwargs["external_overlay"], proxy)
            self.assertTrue(mock_exec.call_args.kwargs["overlay"])
        finally:
            rt_on.close()

        # 2. With --no-overlay (overlay=False) even if overlay_proxy is passed, external_overlay=None & overlay=False
        rt_off = LocalGpuRealtimeRuntime(
            config=cfg,
            adapter=LocalOpenAIAdapter(cfg),
            frame_buffer=InMemoryFrameBuffer(grab_fn=lambda: img),
            dry_run=True,
            overlay=False,
            use_som=False,
            use_daemon=True,
            overlay_proxy=proxy,
        )
        try:
            with patch("skydive_agy.gpu_live.send_daemon_request") as mock_daemon:
                with patch(
                    "skydive_agy.gpu_live.execute_actions",
                    return_value={"ok": True, "executed": ["scroll(-360)"]},
                ) as mock_exec:
                    res = rt_off.handle_command("scroll down")
            self.assertTrue(res.ok)
            mock_daemon.assert_not_called()
            self.assertIsNone(mock_exec.call_args.kwargs["external_overlay"])
            self.assertFalse(mock_exec.call_args.kwargs["overlay"])
        finally:
            rt_off.close()

    @unittest.skipUnless(sys.platform == "win32", "Win32 DWM / WS_EX_NOACTIVATE test")
    def test_hud_win11_polish_fallback_noactivate_and_restore_before_submit(self) -> None:
        # Unsupported DwmSetWindowAttribute must degrade gracefully without crashing HUD init
        with patch("ctypes.windll.dwmapi.DwmSetWindowAttribute", side_effect=OSError("unsupported build")):
            hud_fb = _make_hud()
            hud_fb.close()

        submitted: list[str] = []
        call_order: list[str] = []

        def _on_submit(txt: str) -> None:
            call_order.append(f"submit:{txt}")
            submitted.append(txt)

        hud = _make_hud(on_submit=_on_submit)
        try:
            hud.last_external_hwnd = 77777
            hud.last_external_title = "Calculator"

            noactivate_calls: list[bool] = []
            orig_set_noactivate = hud._set_noactivate

            def _wrapped_noactivate(enabled: bool) -> None:
                noactivate_calls.append(bool(enabled))
                call_order.append(f"noactivate:{enabled}")
                orig_set_noactivate(enabled)

            with patch.object(hud, "poll_external_window", return_value=(77777, "Calculator")):
                with patch.object(hud, "_set_noactivate", side_effect=_wrapped_noactivate):
                    with patch("ctypes.windll.user32.IsWindow", return_value=1):
                        with patch(
                            "ctypes.windll.user32.SetForegroundWindow",
                            side_effect=lambda hwnd: call_order.append(f"setfg:{int(hwnd)}") or 1,
                        ):
                            hud._activate_composer()
                            self.assertIn(False, noactivate_calls)
                            hud.entry.insert(0, "click seven")
                            hud._handle_submit()

            self.assertEqual(submitted, ["click seven"])
            self.assertIn("noactivate:True", call_order)
            self.assertIn("setfg:77777", call_order)
            self.assertLess(call_order.index("noactivate:True"), call_order.index("submit:click seven"))
            self.assertLess(call_order.index("setfg:77777"), call_order.index("submit:click seven"))
        finally:
            hud.close()

    @unittest.skipUnless(sys.platform == "win32", "Win32 RegisterHotKey / PeekMessageW test")
    def test_hud_global_hotkey_wm_hotkey_poll_and_graceful_skip(self) -> None:
        # 1. Already bound RegisterHotKey -> returns 0 -> HUD skips gracefully
        with patch("ctypes.windll.user32.RegisterHotKey", return_value=0):
            hud_skip = _make_hud(withdraw=False, register_hotkey=True)
            try:
                hud_skip.root.withdraw()
            finally:
                hud_skip.close()

        # 2. Successful RegisterHotKey + PeekMessageW WM_HOTKEY (0x0312) activates composer + UnregisterHotKey on close
        peek_state = {"calls": 0}

        def _fake_peek(msg_ptr, _hwnd, _fmin, _fmax, _remove):
            peek_state["calls"] += 1
            if peek_state["calls"] > 1:
                return 0
            msg = ctypes.cast(msg_ptr, ctypes.POINTER(ctypes.wintypes.MSG)).contents
            msg.message = 0x0312
            msg.wParam = 1
            return 1

        with patch("ctypes.windll.user32.RegisterHotKey", return_value=1):
            with patch("ctypes.windll.user32.UnregisterHotKey", return_value=1) as mock_unreg:
                hud = _make_hud(withdraw=False, register_hotkey=True)
                try:
                    hud.root.withdraw()
                    with patch.object(hud, "_activate_composer") as mock_act:
                        with patch("ctypes.windll.user32.PeekMessageW", side_effect=_fake_peek):
                            hud._process_events()
                    mock_act.assert_called_once()
                finally:
                    hud.close()
                mock_unreg.assert_called()

    @unittest.skipUnless(sys.platform == "win32", "Win32 foreground window tracking test")
    def test_hud_tracks_last_external_hwnd_ignoring_skydive_title_and_runtime_uses_it(self) -> None:
        self.assertEqual(HUD_WINDOW_TITLE, "Skydive-AGY Assistant")
        self.assertTrue(is_skydive_hud_title("Skydive-AGY Assistant"))
        self.assertTrue(is_skydive_hud_title("  skydive-agy assistant "))
        self.assertFalse(is_skydive_hud_title("Calculator"))

        hud = _make_hud()
        try:
            fg_windows = [(12345, "Calculator"), (int(hud.root.winfo_id()), "Skydive-AGY Assistant")]
            idx = {"i": 0}

            def _fake_get_fg() -> int:
                return fg_windows[idx["i"]][0]

            def _fake_get_len(_hwnd: int) -> int:
                return len(fg_windows[idx["i"]][1])

            def _fake_get_text(_hwnd: int, buf, _max_len: int) -> int:
                title = fg_windows[idx["i"]][1]
                buf.value = title
                return len(title)

            with patch("ctypes.windll.user32.GetForegroundWindow", side_effect=_fake_get_fg):
                with patch("ctypes.windll.user32.GetWindowTextLengthW", side_effect=_fake_get_len):
                    with patch("ctypes.windll.user32.GetWindowTextW", side_effect=_fake_get_text):
                        hud.poll_external_window()
                        self.assertEqual(hud.get_last_external_window(), (12345, "Calculator"))
                        idx["i"] = 1
                        hud.poll_external_window()
                        # Must NOT overwrite last_external_hwnd with the HUD itself
                        self.assertEqual(hud.get_last_external_window(), (12345, "Calculator"))
        finally:
            hud.close()

        # Runtime resolves target window ignoring "Skydive-AGY Assistant" via external_window_provider
        cfg = AssistantConfig(adapter="local-vlm", local_vlm_url="http://127.0.0.1:11434/api")
        img = Image.new("RGB", (320, 200), (20, 20, 20))
        rt = LocalGpuRealtimeRuntime(
            config=cfg,
            adapter=LocalOpenAIAdapter(cfg),
            frame_buffer=InMemoryFrameBuffer(grab_fn=lambda: img),
            dry_run=True,
            overlay=False,
            use_som=False,
            use_daemon=False,
            external_window_provider=lambda: (54321, "Untitled - Notepad"),
        )
        try:
            with patch("skydive_agy.gpu_live._get_foreground_hwnd", return_value=99999):
                with patch("skydive_agy.gpu_live.get_active_window_title", return_value="Skydive-AGY Assistant"):
                    hwnd, title = rt._resolve_target_window(True)
            self.assertEqual((hwnd, title), (54321, "Untitled - Notepad"))
        finally:
            rt.close()

    def test_hud_live_indicators_toggles_orb_and_notice_pill(self) -> None:
        brain_clicks: list[str] = []
        v2a_states: list[bool] = []

        def _cycle_brain() -> str:
            nxt = "local" if not brain_clicks else "antigravity"
            brain_clicks.append(nxt)
            return nxt

        def _toggle_v2a() -> bool:
            nxt = not (v2a_states[-1] if v2a_states else False)
            v2a_states.append(nxt)
            return nxt

        hud = _make_hud(
            on_brain_mode_cycle=_cycle_brain,
            brain_mode="hybrid",
            on_voice_to_agy_toggle=_toggle_v2a,
            voice_to_agy=False,
            initial_agy_status="AGY Warming...",
        )
        try:
            self.assertEqual(hud.voice_label, "Local Offline Voice (not native Antigravity voice)")
            hud.set_tier("tier2-local-vlm", 142)
            hud.set_agy_status("AGY Warm", warm=True)
            hud.set_listening(True)
            hud.set_audio_level(0.08)
            hud._process_events()
            hud.root.update()

            widgets = _walk_widgets(hud.root)
            label_texts = [str(w.cget("text")) for w in widgets if isinstance(w, tk.Label)]
            self.assertTrue(any("T2" in txt for txt in label_texts), label_texts)
            self.assertTrue(any("142" in txt for txt in label_texts), label_texts)
            self.assertTrue(any("AGY Warm" in txt for txt in label_texts), label_texts)

            # RMS waveform bars move above idle 2px height when listening with RMS=0.08
            hud._animate_wave()
            heights = [
                abs(hud.wave_canvas.coords(bar_id)[3] - hud.wave_canvas.coords(bar_id)[1])
                for bar_id in hud._wave_bars
            ]
            self.assertTrue(any(h > 2.0 for h in heights), heights)

            # Brain switcher & Direct AGY Voice toggle buttons work via UI invoke
            buttons = [w for w in widgets if isinstance(w, tk.Button)]
            brain_btn = next(b for b in buttons if "Hybrid" in str(b.cget("text")))
            v2a_btn = next(b for b in buttons if "AGY" in str(b.cget("text")) and b is not brain_btn)
            brain_btn.invoke()
            self.assertEqual(brain_clicks, ["local"])
            v2a_btn.invoke()
            self.assertEqual(v2a_states, [True])

            # Orb collapse & expand
            hud.toggle_collapse()
            self.assertTrue(hud._is_collapsed)
            hud.toggle_collapse()
            self.assertFalse(hud._is_collapsed)
        finally:
            hud.close()

    def test_confirm_callback_allow_deny_spoken_deadlock_free_toggle_pause_and_headless_fail_closed(self) -> None:
        actions = [DesktopAction(type="open_app", app_name="powershell.exe")]

        # 1. Headless confirm_callback=None MUST fail closed with blocked_high_risk
        ok_none, err_none = gate_actions_with_confirmation(actions, confirm_high_risk=False, confirm_callback=None)
        self.assertFalse(ok_none)
        assert err_none is not None
        self.assertTrue(err_none["blocked_high_risk"])

        # 2. Callback Allow -> proceeds; Deny -> blocks
        seen_cb: list[tuple[str, str]] = []
        ok_allow, err_allow = gate_actions_with_confirmation(
            actions,
            confirm_callback=lambda act, ass: (seen_cb.append((act.type, ass.risk_level)), True)[1],
        )
        self.assertTrue(ok_allow)
        self.assertIsNone(err_allow)
        self.assertEqual(seen_cb, [("open_app", "high")])

        ok_deny, err_deny = gate_actions_with_confirmation(actions, confirm_callback=lambda _a, _s: False)
        self.assertFalse(ok_deny)
        assert err_deny is not None
        self.assertTrue(err_deny["blocked_high_risk"])
        self.assertTrue(err_deny.get("denied_by_user"))

        # 3. Runtime headless regression + confirm_callback wiring + toggle_pause()
        cfg = AssistantConfig(
            adapter="local-vlm",
            local_vlm_url="http://127.0.0.1:11434/api",
            local_vlm_api="ollama",
        )
        img = Image.new("RGB", (320, 200), (15, 25, 35))

        def _risk_vlm(req, timeout=30.0):
            return _FakeHttpResp(
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "spoken_response": "Opening shell.",
                                "status_summary": "Open shell",
                                "done": True,
                                "actions": [{"type": "open_app", "app_name": "powershell.exe"}],
                            }
                        )
                    }
                }
            )

        rt_headless = LocalGpuRealtimeRuntime(
            config=cfg,
            adapter=LocalOpenAIAdapter(cfg, urlopen=_risk_vlm),
            frame_buffer=InMemoryFrameBuffer(grab_fn=lambda: img),
            dry_run=True,
            overlay=False,
            use_som=False,
            use_daemon=False,
            confirm_callback=None,
        )
        try:
            r_blk = rt_headless.handle_command("open shell tool")
            self.assertFalse(r_blk.ok)
            self.assertTrue(r_blk.blocked_high_risk)
        finally:
            rt_headless.close()

        stop_tts_calls = [0]
        rt_cb = LocalGpuRealtimeRuntime(
            config=cfg,
            adapter=LocalOpenAIAdapter(cfg, urlopen=_risk_vlm),
            frame_buffer=InMemoryFrameBuffer(grab_fn=lambda: img),
            dry_run=True,
            overlay=False,
            use_som=False,
            use_daemon=False,
            confirm_callback=lambda _act, _ass: True,
            on_stop_speaking=lambda: stop_tts_calls.__setitem__(0, stop_tts_calls[0] + 1),
        )
        try:
            r_allow = rt_cb.handle_command("open shell tool")
            self.assertTrue(r_allow.ok)
            self.assertFalse(r_allow.blocked_high_risk)
            self.assertEqual(r_allow.executed, ("open_app(powershell.exe)",))

            self.assertTrue(rt_cb.toggle_pause())
            self.assertEqual(stop_tts_calls[0], 1)
            self.assertFalse(rt_cb.toggle_pause())
        finally:
            rt_cb.close()

        # 4. Spoken resolution on HUD NoticePill without deadlock
        hud = _make_hud()
        try:
            results: list[bool] = []
            for decision in (True, False):
                results.clear()
                worker = threading.Thread(
                    target=lambda: results.append(hud.request_confirmation("Delete file", "high risk", timeout_sec=3))
                )
                worker.start()
                deadline = time.perf_counter() + 1.5
                while not hud.is_confirming and time.perf_counter() < deadline:
                    time.sleep(0.01)
                self.assertTrue(hud.is_confirming)
                self.assertTrue(hud.resolve_pending_confirmation(decision))
                worker.join(timeout=2.0)
                self.assertEqual(results, [decision])
                self.assertFalse(hud.is_confirming)
        finally:
            hud.close()

    def test_run_gpu_live_cli_flags_and_check_routing_output(self) -> None:
        args_default = run_gpu_live.parse_args([])
        self.assertFalse(args_default.hud)
        self.assertEqual(args_default.whisper_model, "large-v3-turbo")
        self.assertEqual(args_default.language_allowlist, "ne,en")
        self.assertEqual(args_default.voice_task, "transcribe")
        self.assertFalse(args_default.voice_to_agy)
        self.assertFalse(args_default.agy_dual_model)

        args_hud = run_gpu_live.parse_args(
            [
                "--hud",
                "--whisper-model",
                "base",
                "--language-allowlist",
                "ne,en",
                "--voice-task",
                "translate",
                "--voice-to-agy",
                "--agy-dual-model",
            ]
        )
        self.assertTrue(args_hud.hud)
        self.assertEqual(args_hud.whisper_model, "base")
        self.assertEqual(args_hud.voice_task, "translate")
        self.assertTrue(args_hud.voice_to_agy)
        self.assertTrue(args_hud.agy_dual_model)

        with self.assertRaises(SystemExit):
            run_gpu_live.parse_args(["--hud", "--cli"])
        with self.assertRaises(SystemExit):
            run_gpu_live.parse_args(["--agy-single-model", "--agy-dual-model"])

        # `--check` prints single-model vs dual-model routing accurately + honest voice label
        for extra_flags, expected_substr in (
            ([], "gemini-helium-medium"),
            (["--agy-dual-model"], "gemini-4-carbon-medium"),
        ):
            buf = io.StringIO()
            with patch("sys.stdout", buf):
                with patch(
                    "skydive_agy.adapters.local_openai.LocalOpenAIAdapter.health_check",
                    return_value=SimpleNamespace(ready=True, details="ok", action_required=""),
                ):
                    with patch(
                        "skydive_agy.hybrid_bridge.HybridAntigravityBridge.health_check",
                        return_value=SimpleNamespace(
                            ready=True,
                            uses_existing_agy_quota=True,
                            details="ok",
                            action_required="",
                        ),
                    ):
                        with patch(
                            "skydive_agy.local_voice.FasterWhisperVoiceEngine.status",
                            return_value=SimpleNamespace(
                                display_label="Local Offline Voice (not native Antigravity voice)",
                                stt_available=True,
                                details="ok",
                            ),
                        ):
                            rc = run_gpu_live.main(["--check", *extra_flags])
            self.assertEqual(rc, 0)
            out = buf.getvalue()
            self.assertIn(expected_substr, out)
            self.assertIn("Local Offline Voice (not native Antigravity voice)", out)


if __name__ == "__main__":
    unittest.main()
