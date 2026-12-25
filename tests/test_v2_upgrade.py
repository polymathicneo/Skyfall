"""Offline unit tests for Skydive-AGY v2 upgrades (SoM, Daemon IPC, LocalOpenAIAdapter, mss fallback)."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from skydive_agy.adapters.agy_cli import ModelUnavailableError
from skydive_agy.adapters.local_openai import LocalOpenAIAdapter
from skydive_agy.config import AssistantConfig
from skydive_agy.daemon import DesktopDaemon, send_daemon_request
from skydive_agy.direct_bridge import WindowMatch
from skydive_agy.screen import ScreenFrame, grab_screen_image
from skydive_agy.som import annotate_set_of_marks, load_som_marks, lookup_som_mark, save_som_marks
from skydive_agy.uia_win32 import UIElementInfo


class _FakeHttpResp:
    def __init__(self, payload: dict) -> None:
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> _FakeHttpResp:
        return self

    def __exit__(self, *args: object) -> None:
        return None


class TestV2Upgrade(unittest.TestCase):
    def test_som_annotates_deduplicates_and_persists(self) -> None:
        img = Image.new("RGB", (400, 300), (240, 240, 240))
        elements = [
            UIElementInfo("Seven", "Button", 110, 110, 60, 80, 100, 60),
            UIElementInfo("Seven Inner", "Button", 112, 111, 62, 82, 98, 56),  # duplicate center
            UIElementInfo("Equals", "Button", 2100, 110, 2050, 80, 100, 60),  # secondary monitor
            UIElementInfo("Tiny", "Button", 5, 5, 4, 4, 2, 2),  # skipped (<4px)
        ]
        annotated, marks = annotate_set_of_marks(
            img,
            [elements[0], elements[1], elements[3]],
            origin_x=0,
            origin_y=0,
            scale_x=1.0,
            scale_y=1.0,
        )
        self.assertEqual(annotated.size, (400, 300))
        self.assertEqual(len(marks), 1)
        self.assertEqual(marks[0].mark_id, 1)
        self.assertEqual((marks[0].screen_x, marks[0].screen_y), (110, 110))

        # Secondary monitor offset mapping
        _, marks_sec = annotate_set_of_marks(img, [elements[2]], origin_x=1920, origin_y=0, scale_x=1.0, scale_y=1.0)
        self.assertEqual(len(marks_sec), 1)
        self.assertEqual((marks_sec[0].screen_x, marks_sec[0].screen_y), (2100, 110))

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "som_marks.json"
            save_som_marks(path, marks_sec, window_title="Calc")
            self.assertEqual(len(load_som_marks(path)), 1)
            hit = lookup_som_mark(path, 1)
            self.assertIsNotNone(hit)
            assert hit is not None
            self.assertEqual(hit.name, "Equals")
            self.assertIsNone(lookup_som_mark(path, 99))

    def test_grab_screen_image_falls_back_to_pillow_when_mss_fails(self) -> None:
        fake_img = Image.new("RGB", (64, 48), (10, 20, 30))
        with patch("skydive_agy.screen.ImageGrab.grab", return_value=fake_img):
            with patch("builtins.__import__", side_effect=lambda name, *a, **k: (_ for _ in ()).throw(ImportError()) if name == "mss" else __import__(name, *a, **k)):
                got = grab_screen_image(bbox=(0, 0, 64, 48), all_screens=True)
        self.assertEqual(got.size, (64, 48))

    def test_window_match_supports_is_minimized_field(self) -> None:
        wm = WindowMatch(10, "Explorer", 0, 0, 199, 34, 199, 34, is_minimized=True)
        self.assertTrue(wm.to_dict()["is_minimized"])

    def test_local_openai_adapter_health_and_plan_step(self) -> None:
        cfg = AssistantConfig(adapter="local-vlm", local_vlm_url="http://127.0.0.1:11434/v1", local_vlm_model="qwen2.5vl:3b")

        # 1. Model present -> ready
        ad_ok = LocalOpenAIAdapter(cfg, urlopen=lambda req, timeout=2.0: _FakeHttpResp({"data": [{"id": "qwen2.5vl:3b"}]}))
        h_ok = ad_ok.health_check()
        self.assertTrue(h_ok.ready)
        self.assertFalse(h_ok.uses_existing_agy_quota)

        # 2. Missing requested model -> honest failure, no silent switching
        ad_miss = LocalOpenAIAdapter(cfg, urlopen=lambda req, timeout=2.0: _FakeHttpResp({"data": [{"id": "other-model"}]}))
        h_miss = ad_miss.health_check()
        self.assertFalse(h_miss.ready)
        self.assertIn("qwen2.5vl:3b", h_miss.details)

        # 3. Valid plan_step response parses into AssistantStep
        with tempfile.TemporaryDirectory() as tmp:
            fp = Path(tmp) / "frame.png"
            Image.new("RGB", (100, 80), (0, 0, 0)).save(fp)
            frame = ScreenFrame(
                path=fp,
                width=100,
                height=80,
                timestamp=1.0,
                active_window_title="Notepad",
                visible_windows=("Notepad",),
                changed_ratio=0.5,
            )
            step_json = json.dumps(
                {
                    "spoken_response": "Clicking ok.",
                    "status_summary": "Click ok",
                    "done": True,
                    "actions": [{"type": "click", "x": 50, "y": 40}],
                }
            )
            ad_plan = LocalOpenAIAdapter(
                cfg,
                urlopen=lambda req, timeout=30.0: _FakeHttpResp({"choices": [{"message": {"content": step_json}}]}),
            )
            step = ad_plan.plan_step("Click OK", frame, [])
            self.assertTrue(step.done)
            self.assertEqual(step.actions[0].type, "click")
            self.assertEqual((step.actions[0].x, step.actions[0].y), (50, 40))

    def test_local_openai_adapter_raises_model_unavailable_on_404(self) -> None:
        import urllib.error

        cfg = AssistantConfig(adapter="local-vlm", local_vlm_model="missing:3b")

        def _raise_404(req: object, timeout: float = 30.0) -> None:
            raise urllib.error.HTTPError("http://127.0.0.1:11434/v1/chat/completions", 404, "Not Found", {}, io.BytesIO(b"model not found"))

        with tempfile.TemporaryDirectory() as tmp:
            fp = Path(tmp) / "frame.png"
            Image.new("RGB", (50, 50), (0, 0, 0)).save(fp)
            frame = ScreenFrame(fp, 50, 50, 1.0, "Calc", ("Calc",), 0.1)
            ad = LocalOpenAIAdapter(cfg, urlopen=_raise_404)
            with self.assertRaises(ModelUnavailableError):
                ad.plan_step("test", frame, [])

    def test_daemon_auth_high_risk_block_and_clean_shutdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state_path = root / "daemon.json"
            daemon = DesktopDaemon(state_path=state_path, frames_dir=root / "frames", port=0, headless=True)
            port = daemon.start_background()
            try:
                self.assertGreater(port, 0)
                self.assertTrue(state_path.is_file())

                # Valid token ping
                ping = send_daemon_request(state_path, "ping")
                self.assertIsNotNone(ping)
                assert ping is not None
                self.assertTrue(ping["ok"])

                # Invalid token rejected directly
                bad = daemon.handle_request({"token": "wrong", "op": "ping"})
                self.assertFalse(bad["ok"])

                # High-risk action blocked pre-flight over IPC
                blocked = send_daemon_request(
                    state_path,
                    "act",
                    {"actions": [{"type": "open_app", "app_name": "powershell.exe"}], "dry_run": True},
                )
                self.assertIsNotNone(blocked)
                assert blocked is not None
                self.assertFalse(blocked["ok"])
                self.assertTrue(blocked["blocked_high_risk"])

                # Clean shutdown removes state file
                shut = send_daemon_request(state_path, "shutdown")
                self.assertIsNotNone(shut)
                assert shut is not None
                self.assertTrue(shut["ok"])
            finally:
                daemon.stop()
            self.assertFalse(state_path.is_file())

    def test_security_audit_regressions(self) -> None:
        from skydive_agy.models import DesktopAction
        from skydive_agy.safety import assess_action
        from skydive_agy.uia_win32 import _build_uia_ps_script

        # Alias + superset key combos must still be blocked as high-risk
        self.assertEqual(assess_action(DesktopAction(type="press_keys", keys=("menu", "f4"))).risk_level, "high")
        self.assertEqual(assess_action(DesktopAction(type="press_keys", keys=("lwin", "r"))).risk_level, "high")
        self.assertEqual(assess_action(DesktopAction(type="press_keys", keys=("alt", "f4", "shift"))).risk_level, "high")

        # Forward-slash shell path & script extensions must be blocked as high-risk
        self.assertEqual(assess_action(DesktopAction(type="open_app", app_name="C:/Windows/System32/cmd.exe")).risk_level, "high")
        self.assertEqual(assess_action(DesktopAction(type="open_app", app_name="run_me.bat")).risk_level, "high")
        self.assertEqual(assess_action(DesktopAction(type="open_app", app_name="file:///C:/test.txt")).risk_level, "high")

        # PowerShell single quotes escaped in ps-cold script
        ps = _build_uia_ps_script(1234, "Don't Save", ("Button",), 10)
        self.assertIn("don''t save", ps.lower())

        # LocalOpenAIAdapter rejects non-loopback URL and empty model list
        cfg_ext = AssistantConfig(adapter="local-vlm", local_vlm_url="http://example.com/v1")
        with self.assertRaises(ValueError):
            LocalOpenAIAdapter(cfg_ext)
        cfg_local = AssistantConfig(adapter="local-vlm", local_vlm_model="qwen2.5vl:3b")
        ad_empty = LocalOpenAIAdapter(cfg_local, urlopen=lambda req, timeout=2.0: _FakeHttpResp({"data": []}))
        self.assertFalse(ad_empty.health_check().ready)


if __name__ == "__main__":
    unittest.main()
