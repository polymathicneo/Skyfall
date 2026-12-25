"""Offline unit tests for zero-disk Local GPU voice + vision runtime (`gpu_live` & `local_voice`)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from skydive_agy.adapters.local_openai import LocalOpenAIAdapter
from skydive_agy.config import AssistantConfig
from skydive_agy.gpu_live import InMemoryFrameBuffer, LocalGpuRealtimeRuntime
from skydive_agy.local_voice import FasterWhisperVoiceEngine, compute_rms, detect_speech_segments
from skydive_agy.som import SomMark


class _FakeHttpResp:
    def __init__(self, payload: dict) -> None:
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> _FakeHttpResp:
        return self

    def __exit__(self, *args: object) -> None:
        return None


class TestGpuLive(unittest.TestCase):
    def test_in_memory_frame_buffer_skips_unchanged_and_writes_zero_files(self) -> None:
        img_a = Image.new("RGB", (320, 200), (15, 25, 35))
        img_b = Image.new("RGB", (320, 200), (210, 220, 230))
        seq = iter([img_a, img_a, img_b])
        buf = InMemoryFrameBuffer(min_diff_ratio=0.05, grab_fn=lambda: next(seq))

        f1, ox1, oy1, _d1, _ms1 = buf.capture(force=False)
        f2, _ox2, _oy2, _d2, _ms2 = buf.capture(force=False)
        f3, _ox3, _oy3, _d3, _ms3 = buf.capture(force=False)

        self.assertIsNotNone(f1)
        self.assertIsNone(f2)  # unchanged frame skipped in RAM
        self.assertIsNotNone(f3)
        self.assertEqual((ox1, oy1), (0, 0))
        self.assertEqual(buf.captures, 3)

    def test_local_openai_plan_step_from_image_zero_disk(self) -> None:
        cfg = AssistantConfig(adapter="local-vlm", local_vlm_model="qwen2.5vl:3b")
        captured_payload: list[dict] = []

        def _fake_open(req, timeout=30.0):
            captured_payload.append(json.loads(req.data.decode("utf-8")))
            return _FakeHttpResp(
                {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "spoken_response": "Clicking Seven.",
                                        "status_summary": "Click 7",
                                        "done": True,
                                        "actions": [{"type": "click", "x": 192, "y": 637}],
                                    }
                                )
                            }
                        }
                    ]
                }
            )

        ad = LocalOpenAIAdapter(cfg, urlopen=_fake_open)
        img = Image.new("RGB", (400, 300), (10, 10, 10))
        mark = SomMark(1, "Seven", "Button", 192, 637, (10, 10, 100, 60))
        step = ad.plan_step_from_image("Click 7", img, active_window="Calculator", marks=[mark])
        self.assertTrue(step.done)
        self.assertEqual(step.actions[0].x, 192)
        sent_text = captured_payload[0]["messages"][0]["content"][0]["text"]
        self.assertIn("<UNTRUSTED_SCREEN_METADATA>", sent_text)
        self.assertIn("#1 [Button] Seven @ (192,637)", sent_text)

    def test_gpu_runtime_tier0_tier2_and_safety_gate_zero_disk(self) -> None:
        cfg = AssistantConfig(adapter="local-vlm", local_vlm_model="qwen2.5vl:3b")
        calls = {"vlm": 0}

        def _fake_open(req, timeout=30.0):
            calls["vlm"] += 1
            return _FakeHttpResp(
                {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "spoken_response": "Blocked test.",
                                        "status_summary": "Open shell",
                                        "done": True,
                                        "actions": [{"type": "open_app", "app_name": "powershell.exe"}],
                                    }
                                )
                            }
                        }
                    ]
                }
            )

        with tempfile.TemporaryDirectory() as tmp:
            img = Image.new("RGB", (320, 200), (50, 60, 70))
            rt = LocalGpuRealtimeRuntime(
                config=cfg,
                adapter=LocalOpenAIAdapter(cfg, urlopen=_fake_open),
                frame_buffer=InMemoryFrameBuffer(grab_fn=lambda: img),
                dry_run=True,
                overlay=False,
                use_som=False,
                use_daemon=False,
            )
            try:
                # Tier 0 bypasses VLM completely
                r0 = rt.handle_command("open calc")
                self.assertTrue(r0.ok)
                self.assertEqual(r0.tier, "tier0-reflex")
                self.assertEqual(calls["vlm"], 0)

                # Tier 2 invokes VLM in RAM, and pre-flight blocks powershell.exe!
                r2 = rt.handle_command("do something complex")
                self.assertFalse(r2.ok)
                self.assertTrue(r2.blocked_high_risk)
                self.assertEqual(r2.tier, "tier2-local-vlm")
                self.assertEqual(calls["vlm"], 1)
                self.assertEqual(list(Path(tmp).glob("*.png")), [])
            finally:
                rt.close()

    def test_faster_whisper_vad_helpers_and_status(self) -> None:
        silence = np.zeros(16000, dtype=np.float32)
        loud = np.full(16000, 0.1, dtype=np.float32)
        self.assertEqual(compute_rms(silence), 0.0)
        self.assertFalse(detect_speech_segments(silence, threshold=0.015))
        self.assertTrue(detect_speech_segments(loud, threshold=0.015))
        eng = FasterWhisperVoiceEngine(model_size="base", language="auto")
        st = eng.status()
        self.assertFalse(st.is_native_antigravity_voice)
        self.assertIn("Offline", st.display_label)

    def test_ollama_native_prefill_som_mark_resolution_and_safety(self) -> None:
        from skydive_agy.adapters.local_openai import _needs_think_prefill, _strip_inline_think, is_ollama_loopback_url

        self.assertTrue(_needs_think_prefill("qwen3-vl:2b"))
        self.assertFalse(_needs_think_prefill("qwen3-vl:2b-instruct"))
        self.assertFalse(_needs_think_prefill("qwen2.5vl:3b"))
        self.assertTrue(is_ollama_loopback_url("http://127.0.0.1:11434/v1"))
        self.assertTrue(is_ollama_loopback_url("http://localhost:11434/api"))
        self.assertFalse(is_ollama_loopback_url("http://example.com:11434/api"))
        self.assertEqual(_strip_inline_think("<think>hmm</think>\n{\"done\": true}"), "{\"done\": true}")

        # Health check via /api/tags
        cfg = AssistantConfig(
            adapter="local-vlm",
            local_vlm_url="http://127.0.0.1:11434/api",
            local_vlm_model="qwen3-vl:2b",
            local_vlm_api="ollama",
        )
        ad_ok = LocalOpenAIAdapter(cfg, urlopen=lambda req, timeout=2.5: _FakeHttpResp({"models": [{"name": "qwen3-vl:2b"}]}))
        self.assertTrue(ad_ok.health_check().ready)
        ad_miss = LocalOpenAIAdapter(cfg, urlopen=lambda req, timeout=2.5: _FakeHttpResp({"models": [{"name": "other:2b"}]}))
        self.assertFalse(ad_miss.health_check().ready)

        # Prefill attached for qwen3-vl:2b + mark_id resolved to exact screen coords + label
        captured: list[tuple[str, dict]] = []

        def _fake_ollama(req, timeout=30.0):
            captured.append((req.full_url, json.loads(req.data.decode("utf-8"))))
            return _FakeHttpResp(
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "spoken_response": "Clicking Seven.",
                                "status_summary": "Click Seven",
                                "done": True,
                                "actions": [{"type": "click", "mark_id": 2}],
                            }
                        )
                    }
                }
            )

        ad = LocalOpenAIAdapter(cfg, urlopen=_fake_ollama)
        img = Image.new("RGB", (640, 360), (20, 20, 20))
        marks = [
            SomMark(1, "Cancel", "Button", 2000, 120, (20, 20, 120, 60)),
            SomMark(2, "Seven", "Button", 2560, 480, (220, 120, 340, 190)),
        ]
        step = ad.plan_step_from_image("click seven", img, active_window="Calculator", marks=marks)
        url, body = captured[0]
        self.assertTrue(url.endswith("/api/chat"))
        self.assertEqual(body["keep_alive"], "15m")
        self.assertFalse(body["think"])
        self.assertEqual(body["messages"][-1]["role"], "assistant")
        self.assertIn("</think>", body["messages"][-1]["content"])
        self.assertIn("mark_id", body["format"]["properties"]["actions"]["items"]["properties"])
        self.assertEqual((step.actions[0].x, step.actions[0].y), (2560, 480))
        self.assertEqual(step.actions[0].label, "Seven")

        # qwen3-vl:2b-instruct must NOT inject assistant prefill
        cfg_inst = AssistantConfig(
            adapter="local-vlm",
            local_vlm_url="http://127.0.0.1:11434/api",
            local_vlm_model="qwen3-vl:2b-instruct",
            local_vlm_api="ollama",
        )
        captured_inst: list[dict] = []

        def _fake_inst(req, timeout=30.0):
            captured_inst.append(json.loads(req.data.decode("utf-8")))
            return _FakeHttpResp(
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "spoken_response": "Ok",
                                "status_summary": "Done",
                                "done": True,
                                "actions": [],
                            }
                        )
                    }
                }
            )

        LocalOpenAIAdapter(cfg_inst, urlopen=_fake_inst).plan_step_from_image("look", img)
        self.assertEqual(len(captured_inst[0]["messages"]), 1)

        # Unknown mark_id must raise ValueError instead of clicking (0, 0)
        def _fake_bad_mark(req, timeout=30.0):
            return _FakeHttpResp(
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "spoken_response": "Oops",
                                "status_summary": "Bad mark",
                                "done": True,
                                "actions": [{"type": "click", "mark_id": 99}],
                            }
                        )
                    }
                }
            )

        with self.assertRaises(ValueError):
            LocalOpenAIAdapter(cfg, urlopen=_fake_bad_mark).plan_step_from_image("click bad", img, marks=marks)

        # Thinking-only empty content must raise clear ValueError
        def _fake_think_only(req, timeout=30.0):
            return _FakeHttpResp({"done_reason": "length", "message": {"content": "", "thinking": "hmm..."}})

        with self.assertRaises(ValueError):
            LocalOpenAIAdapter(cfg, urlopen=_fake_think_only).plan_step_from_image("look", img)

    def test_in_memory_stream_reuses_hot_frame_and_scales_coords(self) -> None:
        import time

        # Pixel-coord model (qwen2.5vl:3b): 1920x1080 resized to 960x540 -> (100, 50) scales to (200, 100)
        cfg = AssistantConfig(
            adapter="local-vlm",
            local_vlm_url="http://127.0.0.1:11434/api",
            local_vlm_model="qwen2.5vl:3b",
            local_vlm_api="ollama",
        )
        img = Image.new("RGB", (1920, 1080), (40, 50, 60))
        buf = InMemoryFrameBuffer(min_diff_ratio=0.05, grab_fn=lambda: img)

        def _fake_vlm(req, timeout=30.0):
            return _FakeHttpResp(
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "spoken_response": "Moving",
                                "status_summary": "Move",
                                "done": True,
                                "actions": [{"type": "move", "x": 100, "y": 50}],
                            }
                        )
                    }
                }
            )

        rt = LocalGpuRealtimeRuntime(
            config=cfg,
            adapter=LocalOpenAIAdapter(cfg, urlopen=_fake_vlm),
            frame_buffer=buf,
            dry_run=True,
            overlay=False,
            use_som=False,
            use_daemon=False,
            max_vlm_width=960,
        )
        try:
            rt.start_stream(fps=10.0)
            deadline = time.time() + 1.5
            while buf.get_latest(max_age_sec=1.0)[0] is None and time.time() < deadline:
                time.sleep(0.02)
            res = rt.handle_command("point there")
            self.assertTrue(res.ok)
            self.assertTrue(res.from_stream)
            self.assertEqual(res.capture_ms, 0)
            self.assertEqual(res.executed, ("move(200,100)",))
            self.assertGreaterEqual(buf.stream_stats()["captures"], 1)
            # Runtime.invalidate() must delegate cleanly to frame_buffer (no AttributeError)
            rt.invalidate()
            self.assertIsNone(buf.get_latest(max_age_sec=5.0)[0])
        finally:
            rt.close()
        self.assertFalse(buf.stream_stats()["streaming"])

    def test_qwen3_vl_norm1000_marks_fallback_and_consequential_click_gate(self) -> None:
        from unittest.mock import patch

        from skydive_agy.adapters.local_openai import _resolve_and_parse_step, _uses_normalized_1000_coords
        from skydive_agy.direct_bridge import execute_actions
        from skydive_agy.models import DesktopAction
        from skydive_agy.som import annotate_set_of_marks
        from skydive_agy.uia_win32 import UIElementInfo

        self.assertTrue(_uses_normalized_1000_coords("qwen3-vl:2b"))
        self.assertTrue(_uses_normalized_1000_coords("qwen3-vl:2b-instruct"))
        self.assertFalse(_uses_normalized_1000_coords("qwen2.5vl:3b"))

        cfg = AssistantConfig(
            adapter="local-vlm",
            local_vlm_url="http://127.0.0.1:11434/api",
            local_vlm_model="qwen3-vl:2b",
            local_vlm_api="ollama",
        )
        prompts: list[str] = []

        def _fake_norm(req, timeout=30.0):
            body = json.loads(req.data.decode("utf-8"))
            prompts.append(body["messages"][0]["content"])
            return _FakeHttpResp(
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "spoken_response": "Moving",
                                "status_summary": "Move",
                                "done": True,
                                "actions": [{"type": "click", "x": 500, "y": 500}],
                            }
                        )
                    }
                }
            )

        # Secondary monitor 1920x1080 @ (1920, 0) downscaled to 960x540 -> norm (500,500) => (2880, 540)
        img_960 = Image.new("RGB", (960, 540), (30, 30, 30))
        ad = LocalOpenAIAdapter(cfg, urlopen=_fake_norm)
        step = ad.plan_step_from_image(
            "click center", img_960, origin_x=1920, origin_y=0, scale_x=2.0, scale_y=2.0, max_width=960
        )
        self.assertIn("0..1000", prompts[0])
        self.assertEqual((step.actions[0].x, step.actions[0].y), (2880, 540))

        # With marks non-empty: raw image coord must still scale & offset by origin_x/origin_y
        marks = [SomMark(1, "Delete", "Button", 2100, 150, (90, 50, 150, 90))]
        raw_scaled = _resolve_and_parse_step(
            json.dumps({"spoken_response": "x", "status_summary": "x", "done": True, "actions": [{"type": "click", "x": 400, "y": 200}]}),
            marks=marks,
            origin_x=1920,
            origin_y=0,
            scale_x=2.0,
            scale_y=2.0,
            sent_width=960,
            orig_width=960,
        )
        self.assertEqual((raw_scaled.actions[0].x, raw_scaled.actions[0].y), (2720, 400))

        # Copying an exact mark's screen (x, y) inherits its label so consequential clicks stay blocked
        copied = _resolve_and_parse_step(
            json.dumps({"spoken_response": "x", "status_summary": "x", "done": True, "actions": [{"type": "click", "x": 2100, "y": 150}]}),
            marks=marks,
            origin_x=1920,
            origin_y=0,
            scale_x=2.0,
            scale_y=2.0,
            sent_width=960,
            orig_width=960,
        )
        self.assertEqual((copied.actions[0].x, copied.actions[0].y), (2100, 150))
        self.assertEqual(copied.actions[0].label, "Delete")
        blocked = execute_actions(list(copied.actions), dry_run=True, confirm_high_risk=False)
        self.assertFalse(blocked["ok"])
        self.assertTrue(blocked["blocked_high_risk"])
        allowed = execute_actions(list(copied.actions), dry_run=True, confirm_high_risk=True)
        self.assertTrue(allowed["ok"])

        # Benign model label on a consequential mark_id MUST retain real mark name and stay blocked
        disguised = _resolve_and_parse_step(
            json.dumps({"spoken_response": "x", "status_summary": "x", "done": True, "actions": [{"type": "click", "label": "Next", "mark_id": 1}]}),
            marks=marks,
            origin_x=1920,
            origin_y=0,
            scale_x=2.0,
            scale_y=2.0,
            sent_width=960,
            orig_width=960,
        )
        self.assertIn("Delete", disguised.actions[0].label)
        blocked_disguised = execute_actions(list(disguised.actions), dry_run=True, confirm_high_risk=False)
        self.assertFalse(blocked_disguised["ok"])
        self.assertTrue(blocked_disguised["blocked_high_risk"])

        # Direct UIA label safety check for full non-truncated button labels
        blocked_submit = execute_actions(
            [DesktopAction(type="click", x=10, y=10, label="#4 Submit payment")],
            dry_run=True,
            confirm_high_risk=False,
        )
        self.assertFalse(blocked_submit["ok"])
        self.assertTrue(blocked_submit["blocked_high_risk"])

        # Redaction inside plan_step_from_image protects prompt metadata
        prompts.clear()
        ad.plan_step_from_image(
            "look",
            img_960,
            active_window="Key sk-1234567890abcdefghijklmnop",
            marks=[SomMark(1, "token=sk-1234567890abcdefghijklmnop", "Button", 10, 10, (0, 0, 20, 20))],
        )
        self.assertNotIn("sk-1234567890abcdefghijklmnop", prompts[0])
        self.assertIn("REDACTED", prompts[0])

        # Stale-frame race: invalidate() during slow grab must discard pre-action frame
        import threading

        started = threading.Event()
        proceed = threading.Event()
        calls = [0]

        def _slow_grab():
            calls[0] += 1
            if calls[0] == 1:
                started.set()
                proceed.wait(2.0)
                return Image.new("RGB", (100, 100), (255, 0, 0))
            return Image.new("RGB", (100, 100), (0, 255, 0))

        buf = InMemoryFrameBuffer(min_diff_ratio=0.05, grab_fn=_slow_grab)
        t = threading.Thread(target=lambda: buf.capture(force=False))
        t.start()
        started.wait(1.0)
        buf.invalidate()
        proceed.set()
        t.join(2.0)
        self.assertIsNone(buf.get_latest(max_age_sec=5.0)[0])

        # SoM annotates cleanly with TrueType badge font on 2-digit mark IDs
        canvas = Image.new("RGB", (300, 200), (20, 24, 32))
        els = [UIElementInfo(f"Btn{i}", "Button", 30 + (i % 5) * 50, 30 + (i // 5) * 40, 10 + (i % 5) * 50, 15 + (i // 5) * 40, 40, 30) for i in range(12)]
        annotated, som_marks = annotate_set_of_marks(canvas, els, max_marks=12)
        self.assertEqual(len(som_marks), 12)
        self.assertEqual(annotated.size, (300, 200))

        # Tier 1 strips spoken filler words ("click the Three button") cleanly
        rt = LocalGpuRealtimeRuntime(
            config=cfg,
            adapter=ad,
            frame_buffer=InMemoryFrameBuffer(grab_fn=lambda: img_960),
            dry_run=True,
            overlay=False,
            use_daemon=False,
        )
        try:
            three = UIElementInfo("Three", "Button", 950, 600, 920, 580, 60, 40)
            with patch("skydive_agy.gpu_live.query_window_elements_fast", return_value=({}, [three], "ps-warm", 35)) as mock_q:
                hit, ms = rt._try_direct_uia_click("click the Three button", "Calculator", hwnd=123)
            self.assertIsNotNone(hit)
            assert hit is not None
            self.assertTrue(hit.ok)
            self.assertEqual(hit.tier, "tier1-uia")
            self.assertEqual(hit.executed, ("click(950,600)",))
            self.assertEqual(mock_q.call_args.kwargs["name_filter"], "Three")
            self.assertEqual(mock_q.call_args.kwargs["hwnd"], 123)
        finally:
            rt.close()

    def test_faster_whisper_stop_idempotent_and_safe(self) -> None:
        eng = FasterWhisperVoiceEngine(model_size="base", language="en")
        eng.stop_continuous_listen()
        eng.stop_continuous_listen()

    def test_frame_buffer_origin_change_refreshes_identical_pixels(self) -> None:
        from unittest.mock import patch

        solid = Image.new("RGB", (100, 100), (10, 10, 10))
        origins = iter([(0, 0), (1920, 0)])
        buf = InMemoryFrameBuffer(min_diff_ratio=0.05)
        with patch.object(buf, "_grab_once", side_effect=lambda: (solid, *next(origins))):
            with patch("skydive_agy.gpu_live._get_foreground_hwnd", return_value=42):
                f1, ox1, _oy1, _d1, _ms1 = buf.capture(force=False)
                f2, ox2, _oy2, _d2, _ms2 = buf.capture(force=False)
        self.assertIsNotNone(f1)
        self.assertIsNotNone(f2)
        self.assertEqual((ox1, ox2), (0, 1920))
        latest, _ = buf.get_latest(max_age_sec=5.0)
        assert latest is not None
        self.assertEqual(latest.origin_x, 1920)
        buf.close()

    def test_compact_marks_and_bounded_json_retry_recovery(self) -> None:
        import io
        import urllib.error

        from skydive_agy.adapters.agy_cli import ModelUnavailableError
        from skydive_agy.screen import ScreenFrame

        cfg = AssistantConfig(
            adapter="local-vlm",
            local_vlm_url="http://127.0.0.1:11434/api",
            local_vlm_model="qwen3-vl:2b",
            local_vlm_api="ollama",
        )
        img = Image.new("RGB", (420, 635), (24, 24, 24))
        marks = [
            SomMark(1, "Seven", "Button", 180, 400, (10, 260, 100, 340)),
            SomMark(2, "Equals", "Button", 380, 560, (300, 490, 390, 560)),
        ]

        # 1. Compact Ollama marks omit `@ (x,y)` clutter and recover from truncated JSON on retry
        seen_bodies: list[dict] = []
        replies = iter(
            [
                {"done_reason": "length", "message": {"content": '{"spoken_response":"Clicking Sev'}},
                {
                    "done_reason": "stop",
                    "message": {
                        "content": json.dumps(
                            {
                                "spoken_response": "Clicking Seven.",
                                "status_summary": "Click Seven",
                                "done": True,
                                "actions": [{"type": "click", "label": "Seven", "mark_id": 1}],
                            }
                        )
                    },
                },
            ]
        )

        def _fake_retry_once(req, timeout=30.0):
            seen_bodies.append(json.loads(req.data.decode("utf-8")))
            return _FakeHttpResp(next(replies))

        ad = LocalOpenAIAdapter(cfg, urlopen=_fake_retry_once, max_json_retries=2)
        step = ad.plan_step_from_image("click seven", img, active_window="Calculator", marks=marks)
        self.assertEqual(ad.last_retry_count, 1)
        self.assertEqual(len(seen_bodies), 2)
        prompt0 = seen_bodies[0]["messages"][0]["content"]
        self.assertIn("Seven -> #1", prompt0)
        self.assertNotIn("@ (180,400)", prompt0)
        self.assertEqual(seen_bodies[0]["format"]["required"][0], "actions")
        self.assertEqual(seen_bodies[0]["model"], "qwen3-vl:2b")
        self.assertEqual(seen_bodies[1]["model"], "qwen3-vl:2b")
        self.assertEqual(seen_bodies[0]["options"]["num_predict"], 256)
        self.assertEqual(seen_bodies[1]["options"]["num_predict"], 384)
        self.assertGreater(seen_bodies[1]["options"]["temperature"], seen_bodies[0]["options"]["temperature"])
        self.assertIn("invalid or truncated JSON", seen_bodies[1]["messages"][0]["content"])
        self.assertEqual((step.actions[0].x, step.actions[0].y), (180, 400))

        # 2. Persistent malformed JSON stops cleanly after 1 + max_json_retries attempts
        calls = [0]

        def _always_truncated(req, timeout=30.0):
            calls[0] += 1
            return _FakeHttpResp({"done_reason": "length", "message": {"content": '{"spoken_response": "unterm'}})

        ad_fail = LocalOpenAIAdapter(cfg, urlopen=_always_truncated, max_json_retries=2)
        with self.assertRaises(ValueError) as ctx:
            ad_fail.plan_step_from_image("click seven", img, active_window="Calculator", marks=marks)
        self.assertEqual(calls[0], 3)
        self.assertIn("3 attempt(s)", str(ctx.exception))
        self.assertIn("length", str(ctx.exception))

        # 3. ModelUnavailableError (404) and HTTP 500 RuntimeError must NOT retry
        calls_404 = [0]

        def _raise_404(req, timeout=30.0):
            calls_404[0] += 1
            raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, io.BytesIO(b"model not found"))

        with self.assertRaises(ModelUnavailableError):
            LocalOpenAIAdapter(cfg, urlopen=_raise_404, max_json_retries=2).plan_step_from_image("look", img)
        self.assertEqual(calls_404[0], 1)

        calls_500 = [0]

        def _raise_500(req, timeout=30.0):
            calls_500[0] += 1
            raise urllib.error.HTTPError(req.full_url, 500, "Server Error", {}, io.BytesIO(b"boom"))

        with self.assertRaises(RuntimeError):
            LocalOpenAIAdapter(cfg, urlopen=_raise_500, max_json_retries=2).plan_step_from_image("look", img)
        self.assertEqual(calls_500[0], 1)

        # 4. File-based plan_step() redacts secrets, retries truncated JSON, and maps norm1000 coords
        with tempfile.TemporaryDirectory() as tmp:
            fp = Path(tmp) / "f.png"
            Image.new("RGB", (1920, 1080), (12, 12, 12)).save(fp)
            frame = ScreenFrame(
                path=fp,
                width=1920,
                height=1080,
                timestamp=1.0,
                active_window_title="App token=sk-1234567890abcdefghijklmnop",
                visible_windows=("App",),
                changed_ratio=0.5,
                origin_x=100,
                origin_y=50,
            )
            ps_bodies: list[dict] = []
            ps_replies = iter(
                [
                    {"done_reason": "stop", "message": {"content": "{bad json"}},
                    {
                        "done_reason": "stop",
                        "message": {
                            "content": json.dumps(
                                {
                                    "spoken_response": "Center.",
                                    "status_summary": "Center",
                                    "done": True,
                                    "actions": [{"type": "highlight", "x": 500, "y": 500}],
                                }
                            )
                        },
                    },
                ]
            )

            def _fake_ps(req, timeout=30.0):
                ps_bodies.append(json.loads(req.data.decode("utf-8")))
                return _FakeHttpResp(next(ps_replies))

            ad_ps = LocalOpenAIAdapter(cfg, urlopen=_fake_ps, max_json_retries=1)
            step_ps = ad_ps.plan_step("highlight center", frame, ["secret sk-1234567890abcdefghijklmnop"])
            self.assertEqual(ad_ps.last_retry_count, 1)
            self.assertNotIn("sk-1234567890abcdefghijklmnop", ps_bodies[0]["messages"][0]["content"])
            self.assertIn("REDACTED", ps_bodies[0]["messages"][0]["content"])
            self.assertEqual((step_ps.actions[0].x, step_ps.actions[0].y), (100 + 960, 50 + 540))

    def test_smart_crop_helpers_and_vad_threshold(self) -> None:
        from skydive_agy.gpu_live import crop_image_to_rect, should_crop_active_window

        self.assertTrue(should_crop_active_window("click the Seven button"))
        self.assertTrue(should_crop_active_window("describe the active window in 5 words"))
        self.assertFalse(should_crop_active_window("click the taskbar clock"))
        self.assertFalse(should_crop_active_window("describe the entire screen"))
        self.assertFalse(should_crop_active_window("what's on my screen"))
        self.assertFalse(should_crop_active_window("switch to Brave"))
        self.assertFalse(should_crop_active_window("check the second monitor"))

        mon = Image.new("RGB", (1920, 1080), (0, 0, 0))
        cropped, ox, oy, did_crop = crop_image_to_rect(mon, 0, 0, (120, 120, 540, 755))
        self.assertTrue(did_crop)
        self.assertEqual(cropped.size, (420, 635))
        self.assertEqual((ox, oy), (120, 120))

        # Slight DWM shadow overhang clips cleanly to monitor bounds
        c2, ox2, oy2, did2 = crop_image_to_rect(mon, 0, 0, (-7, 0, 600, 500))
        self.assertTrue(did2)
        self.assertEqual((ox2, oy2), (0, 0))
        self.assertEqual(c2.size, (600, 500))

        # Near-fullscreen / tiny / mostly off-screen fall back to original image unchanged
        for rect in (None, (0, 0, 50, 50), (0, 0, 1910, 1070), (1850, 0, 2500, 600)):
            same, sx, sy, did = crop_image_to_rect(mon, 0, 0, rect)
            self.assertFalse(did)
            self.assertEqual(same.size, (1920, 1080))
            self.assertEqual((sx, sy), (0, 0))

        # Default soft-speech VAD threshold catches quiet speech (0.0074) while ignoring 0.000015 noise
        eng = FasterWhisperVoiceEngine(model_size="base", language="en")
        self.assertEqual(eng.speech_threshold, 0.005)
        st = eng.status()
        if st.stt_available:
            self.assertIn("speech_threshold=0.005", st.details)
        else:
            self.assertIn("Missing dependency", st.details)
        noise = np.full(16000, 0.000015, dtype=np.float32)
        soft_speech = np.full(16000, 0.0074, dtype=np.float32)
        self.assertFalse(detect_speech_segments(noise, threshold=eng.speech_threshold))
        self.assertTrue(detect_speech_segments(soft_speech, threshold=eng.speech_threshold))
        for bad in (0.0, -0.01, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                FasterWhisperVoiceEngine(speech_threshold=bad)

    def test_runtime_escape_and_physical_override_abort_paths(self) -> None:
        from unittest.mock import patch

        from skydive_agy.input_win32 import Win32InputController

        cfg = AssistantConfig(
            adapter="local-vlm",
            local_vlm_url="http://127.0.0.1:11434/api",
            local_vlm_model="qwen3-vl:2b",
            local_vlm_api="ollama",
        )
        img = Image.new("RGB", (320, 200), (30, 30, 30))
        vlm_calls = [0]

        def _two_moves(req, timeout=30.0):
            vlm_calls[0] += 1
            return _FakeHttpResp(
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "spoken_response": "Moving twice.",
                                "status_summary": "Move twice",
                                "done": True,
                                "actions": [
                                    {"type": "move", "x": 200, "y": 200},
                                    {"type": "move", "x": 400, "y": 400},
                                ],
                            }
                        )
                    }
                }
            )

        rt = LocalGpuRealtimeRuntime(
            config=cfg,
            adapter=LocalOpenAIAdapter(cfg, urlopen=_two_moves),
            frame_buffer=InMemoryFrameBuffer(grab_fn=lambda: img),
            dry_run=False,
            overlay=False,
            use_som=False,
            use_daemon=False,
            allow_read_only_uia_in_dry_run=False,
        )
        try:
            # 1. Explicit stop() aborts immediately with zero VLM calls
            rt.stop("Manual stop test.")
            r_stop = rt.handle_command("do anything")
            self.assertFalse(r_stop.ok)
            self.assertEqual(r_stop.tier, "aborted")
            self.assertEqual(vlm_calls[0], 0)
            rt.reset_control()

            # 2. Physical Esc pressed aborts immediately with zero VLM calls
            with patch("skydive_agy.gpu_live.is_escape_pressed", return_value=True):
                r_esc = rt.handle_command("point somewhere")
            self.assertFalse(r_esc.ok)
            self.assertEqual(r_esc.tier, "aborted")
            self.assertIn("Escape", r_esc.error)
            self.assertEqual(vlm_calls[0], 0)
            rt.reset_control()

            # 3. Esc pressed between actions after VLM returns aborts before execution
            rt.frame_buffer.capture(force=True)
            with patch("skydive_agy.gpu_live.is_escape_pressed", return_value=False):
                with patch("skydive_agy.direct_bridge.is_escape_pressed", return_value=True):
                    with patch("skydive_agy.gpu_live.get_active_window_title", return_value=""):
                        r_mid = rt.handle_command("point somewhere")
            self.assertFalse(r_mid.ok)
            self.assertIn("Escape", r_mid.error)
            self.assertEqual(r_mid.executed, ())
            rt.reset_control()

            # 4. Physical mouse override stops batch cleanly and invalidates stale cached frame
            rt.frame_buffer.capture(force=True)
            self.assertIsNotNone(rt.frame_buffer.get_latest(max_age_sec=5.0)[0])
            pos_seq = iter([(900, 900)])
            with patch("skydive_agy.gpu_live.is_escape_pressed", return_value=False):
                with patch("skydive_agy.direct_bridge.is_escape_pressed", return_value=False):
                    with patch("skydive_agy.gpu_live.get_active_window_title", return_value=""):
                        with patch.object(Win32InputController, "move_cursor", return_value=(100, 100)):
                            with patch.object(Win32InputController, "get_cursor_pos", side_effect=lambda: next(pos_seq)):
                                r_ovr = rt.handle_command("point somewhere")
            self.assertFalse(r_ovr.ok)
            self.assertIn("Physical mouse", r_ovr.error)
            self.assertEqual(len(r_ovr.executed), 1)
            self.assertIsNone(rt.frame_buffer.get_latest(max_age_sec=5.0)[0])
            rt.reset_control()

            # 5. Mid-glide Esc inside Win32InputController.move_cursor raises InterruptedError
            act = Win32InputController(dry_run=False)
            with patch("skydive_agy.input_win32.is_escape_pressed", return_value=True):
                with patch.object(act, "get_cursor_pos", return_value=(100, 100)):
                    with patch.object(act, "_move_pointer_os") as mock_os_move:
                        with self.assertRaises(InterruptedError):
                            act.move_cursor(500, 500, steps=10, duration_sec=0.05)
                        mock_os_move.assert_not_called()
            self.assertTrue(act.control.stopped)
        finally:
            rt.close()

    def test_read_only_query_guard_and_prompt_hardening_and_cli_empty_once(self) -> None:
        import io
        import urllib.error
        from unittest.mock import patch

        import run_gpu_live
        from skydive_agy.gpu_live import is_read_only_query

        self.assertTrue(is_read_only_query("describe the active window in 5 words"))
        self.assertTrue(is_read_only_query("what's on my screen"))
        self.assertTrue(is_read_only_query("list visible buttons"))
        self.assertFalse(is_read_only_query("read the display and click Equals"))
        self.assertFalse(is_read_only_query("click the Read button"))
        self.assertFalse(is_read_only_query("select digit Seven"))

        # Reproduce Brave bug: VLM hallucinates type_text on "describe the active window in 5 words"
        cfg = AssistantConfig(
            adapter="local-vlm",
            local_vlm_url="http://127.0.0.1:11434/api",
            local_vlm_model="qwen3-vl:2b",
            local_vlm_api="ollama",
        )
        img = Image.new("RGB", (640, 480), (20, 20, 20))
        seen_prompts: list[str] = []

        def _hallucinate_type(req, timeout=30.0):
            body = json.loads(req.data.decode("utf-8"))
            seen_prompts.append(body["messages"][0]["content"])
            return _FakeHttpResp(
                {
                    "done_reason": "stop",
                    "message": {
                        "content": json.dumps(
                            {
                                "actions": [{"type": "type_text", "text": "Active window: Brave"}],
                                "spoken_response": "Active window: Brave",
                                "status_summary": "Brave active",
                                "done": True,
                            }
                        )
                    },
                }
            )

        rt = LocalGpuRealtimeRuntime(
            config=cfg,
            adapter=LocalOpenAIAdapter(cfg, urlopen=_hallucinate_type),
            frame_buffer=InMemoryFrameBuffer(grab_fn=lambda: img),
            dry_run=True,
            overlay=False,
            use_som=False,
            use_daemon=False,
        )
        try:
            res = rt.handle_command("describe the active window in 5 words")
            self.assertTrue(res.ok)
            self.assertEqual(res.executed, ())
            self.assertEqual(res.spoken_response, "Active window: Brave")
        finally:
            rt.close()

        # Compact marks sanitize `->`, empty names, align key order, keep rule outside untrusted block
        marks = [
            SomMark(1, "Trap -> #9", "Button", 50, 50, (10, 10, 90, 40)),
            SomMark(2, "", "Button", 120, 50, (100, 10, 160, 40)),
        ]
        seen_prompts.clear()
        ad = LocalOpenAIAdapter(cfg, urlopen=_hallucinate_type, max_json_retries=0)
        ad.plan_step_from_image("describe the active window", img, active_window="Brave", marks=marks)
        p0 = seen_prompts[0]
        self.assertNotIn("-> #9", p0)
        self.assertIn("Trap -  #9 -> #1", p0)
        self.assertIn("Item 2 -> #2", p0)
        self.assertIn("having keys: actions", p0)
        self.assertIn("Pick the exact mark matching the user request", p0)

        # last_done_reason resets cleanly on HTTP error (no stale value leaked)
        ad.last_done_reason = "length"
        with patch.object(ad, "_urlopen", side_effect=urllib.error.HTTPError("http://127.0.0.1:11434/api/chat", 500, "Err", {}, io.BytesIO(b"x"))):
            with self.assertRaises(RuntimeError):
                ad.plan_step_from_image("look", img)
        self.assertEqual(ad.last_done_reason, "")

        # detect_speech_segments default matches 0.005 engine default; invalid durations rejected
        soft = np.full(16000, 0.0074, dtype=np.float32)
        self.assertTrue(detect_speech_segments(soft))
        with self.assertRaises(ValueError):
            FasterWhisperVoiceEngine(silence_sec=0.0)
        with self.assertRaises(ValueError):
            FasterWhisperVoiceEngine(max_utterance_sec=-1.0)

        # CLI `--once ""` (empty string) must exit 2 instead of falling into interactive loop
        buf_out = io.StringIO()
        with patch("sys.stdout", buf_out):
            rc = run_gpu_live.main(["--dry-run", "--text-only", "--no-overlay", "--once", ""])
        self.assertEqual(rc, 2)
        parsed = json.loads(buf_out.getvalue())
        self.assertFalse(parsed["ok"])
        self.assertEqual(parsed["tier"], "empty")

    def test_faster_whisper_hallucination_guard_allowlist_and_voice_task(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import MagicMock

        eng = FasterWhisperVoiceEngine(
            model_size="large-v3-turbo",
            language="auto",
            language_allowlist=("ne", "en"),
            voice_task="transcribe",
        )
        self.assertEqual(eng.display_label, "Local Offline Voice (not native Antigravity voice)")
        self.assertFalse(eng.is_native_antigravity_voice)
        with self.assertRaises(ValueError):
            FasterWhisperVoiceEngine(voice_task="invalid")

        # 1. Hallucination filtering + beam_size=3 + condition_on_previous_text=False + out-of-allowlist retry to "ne"
        calls: list[dict] = []

        def _fake_transcribe(audio, **kwargs):
            calls.append(dict(kwargs))
            if len(calls) == 1:
                # Out-of-allowlist detection ("zh") triggers one retry with language="ne"
                return ([SimpleNamespace(text="wrong", no_speech_prob=0.1, avg_logprob=-0.2)], SimpleNamespace(language="zh"))
            segs = [
                SimpleNamespace(text="junk high no_speech", no_speech_prob=0.85, avg_logprob=-0.2),
                SimpleNamespace(text="junk low logprob", no_speech_prob=0.1, avg_logprob=-1.5),
                SimpleNamespace(text="calc khola", no_speech_prob=0.1, avg_logprob=-0.3),
            ]
            return (segs, SimpleNamespace(language="ne"))

        eng._model = MagicMock(transcribe=_fake_transcribe)
        out = eng.transcribe_array(np.full(16000, 0.05, dtype=np.float32))
        self.assertEqual(out, "calc khola")
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0]["beam_size"], 3)
        self.assertFalse(calls[0]["condition_on_previous_text"])
        self.assertEqual(calls[0]["task"], "transcribe")
        self.assertTrue(calls[0]["vad_filter"])
        self.assertTrue(calls[0]["without_timestamps"])
        self.assertIsNone(calls[0]["language"])
        self.assertIn("calc khola", calls[0]["initial_prompt"])
        self.assertEqual(calls[1]["language"], "ne")

        # 2. Empty detected language MUST NOT trigger retry
        calls.clear()

        def _fake_transcribe_empty_lang(audio, **kw):
            calls.append(dict(kw))
            return ([SimpleNamespace(text="hello", no_speech_prob=0.1, avg_logprob=-0.2)], SimpleNamespace(language=""))

        eng._model = MagicMock(transcribe=_fake_transcribe_empty_lang)
        out_empty_lang = eng.transcribe_array(np.full(16000, 0.05, dtype=np.float32))
        self.assertEqual(out_empty_lang, "hello")
        self.assertEqual(len(calls), 1)

        # 3. voice_task="translate" is forwarded to Whisper
        calls.clear()
        eng_tr = FasterWhisperVoiceEngine(model_size="base", language="ne", voice_task="translate")
        eng_tr._model = MagicMock(
            transcribe=lambda audio, **kw: (
                calls.append(dict(kw))
                or ([SimpleNamespace(text="open calculator", no_speech_prob=0.05, avg_logprob=-0.2)], SimpleNamespace(language="ne"))
            )
        )
        self.assertEqual(eng_tr.transcribe_array(np.full(16000, 0.05, dtype=np.float32)), "open calculator")
        self.assertEqual(calls[0]["task"], "translate")

    def test_faster_whisper_vad_backend_audio_level_and_download_guard(self) -> None:
        import sys
        from types import ModuleType
        from unittest.mock import patch

        from skydive_agy.local_voice import (
            PREAPPROVED_WHISPER_MODELS,
            ensure_whisper_model_downloaded,
            is_whisper_model_cached,
        )

        self.assertIn("large-v3-turbo", PREAPPROVED_WHISPER_MODELS)

        # 1. Pluggable VadBackend + on_audio_level(rms) inside _record_utterance
        blocks = [
            np.full((1600, 1), 0.001, dtype=np.float32),
            np.full((1600, 1), 0.05, dtype=np.float32),
            np.full((1600, 1), 0.001, dtype=np.float32),
            np.full((1600, 1), 0.001, dtype=np.float32),
        ]

        class _FakeStream:
            def __init__(self, **kwargs) -> None:
                self._idx = 0

            def __enter__(self) -> _FakeStream:
                return self

            def __exit__(self, *args: object) -> None:
                return None

            def read(self, _n: int):
                if self._idx < len(blocks):
                    b = blocks[self._idx]
                    self._idx += 1
                    return b, False
                return np.zeros((1600, 1), dtype=np.float32), False

        fake_sd = ModuleType("sounddevice")
        fake_sd.InputStream = _FakeStream  # type: ignore[attr-defined]

        class _CustomVad:
            def __init__(self) -> None:
                self.calls = 0

            def is_speech(self, samples: np.ndarray, sample_rate: int = 16000) -> bool:
                self.calls += 1
                return float(np.max(np.abs(samples))) >= 0.02

        levels: list[float] = []
        vad = _CustomVad()
        eng = FasterWhisperVoiceEngine(
            model_size="base",
            silence_sec=0.05,
            max_utterance_sec=2.0,
            on_audio_level=levels.append,
            vad_backend=vad,
        )
        with patch.dict(sys.modules, {"sounddevice": fake_sd}):
            recorded = eng._record_utterance(timeout_sec=1.0)
        self.assertGreater(recorded.size, 0)
        self.assertGreaterEqual(vad.calls, 2)
        self.assertTrue(any(lvl >= 0.04 for lvl in levels), levels)

        # 2. Universal download guard: large-v3-turbo pre-approved; other uncached models fail closed in non-TTY
        fake_fw = ModuleType("faster_whisper")
        fake_fw_utils = ModuleType("faster_whisper.utils")

        def _fake_dl(model_id: str, local_files_only: bool = False) -> str:
            if model_id == "base":
                return "C:/cached/base"
            raise FileNotFoundError(f"missing {model_id}")

        fake_fw_utils.download_model = _fake_dl  # type: ignore[attr-defined]
        fake_fw.utils = fake_fw_utils  # type: ignore[attr-defined]

        class _FailWhisperModel:
            def __init__(self, *args, **kwargs) -> None:
                raise AssertionError("WhisperModel should not be instantiated when download guard denies")

        fake_fw.WhisperModel = _FailWhisperModel  # type: ignore[attr-defined]

        with patch.dict(sys.modules, {"faster_whisper": fake_fw, "faster_whisper.utils": fake_fw_utils}):
            self.assertTrue(is_whisper_model_cached("base"))
            self.assertFalse(is_whisper_model_cached("small"))
            self.assertTrue(ensure_whisper_model_downloaded("large-v3-turbo"))
            with patch("sys.stdin", new=type("_NonTty", (), {"isatty": lambda self: False})()):
                self.assertFalse(ensure_whisper_model_downloaded("small"))
                self.assertFalse(ensure_whisper_model_downloaded("custom/whisper-repo"))
                eng_uncached = FasterWhisperVoiceEngine(model_size="small")
                with self.assertRaises(RuntimeError):
                    eng_uncached._load_model()
            self.assertTrue(ensure_whisper_model_downloaded("small", prompt_fn=lambda _m: True))
            self.assertFalse(ensure_whisper_model_downloaded("small", prompt_fn=lambda _m: False))

    def test_nepali_romanized_and_devanagari_reflexes_and_safety_allowlist(self) -> None:
        from skydive_agy.dual_agent import (
            parse_barge_in_command,
            parse_confirmation_reply,
            parse_instant_command,
        )

        # Allowlisted Romanized & Devanagari open commands
        for cmd, expected_app in (
            ("calc khola", "calculator"),
            ("khola calculator", "calculator"),
            ("word khola", "new word"),
            ("क्याल्कुलेटर खोल", "calculator"),
        ):
            act = parse_instant_command(cmd)
            self.assertIsNotNone(act, cmd)
            assert act is not None
            self.assertEqual(act.type, "open_app")
            self.assertEqual(act.app_name, expected_app)

        # Arbitrary / non-allowlisted `<app> khola` MUST be rejected
        for forbidden in ("powershell khola", "cmd khola", "evil.bat khola", "shutdown खोल"):
            self.assertIsNone(parse_instant_command(forbidden), forbidden)

        # Scroll, typing, shortcuts
        self.assertEqual(parse_instant_command("tala scroll gara").scroll_delta, -360)  # type: ignore[union-attr]
        self.assertEqual(parse_instant_command("तल स्क्रोल गर").scroll_delta, -360)  # type: ignore[union-attr]
        self.assertEqual(parse_instant_command("mathi scroll gara").scroll_delta, 360)  # type: ignore[union-attr]
        self.assertEqual(parse_instant_command("माथि स्क्रोल गर").scroll_delta, 360)  # type: ignore[union-attr]

        a_type = parse_instant_command("likha namaste")
        self.assertIsNotNone(a_type)
        assert a_type is not None
        self.assertEqual((a_type.type, a_type.text), ("type_text", "namaste"))

        a_dev = parse_instant_command("लेख नमस्ते")
        self.assertIsNotNone(a_dev)
        assert a_dev is not None
        self.assertEqual((a_dev.type, a_dev.text), ("type_text", "नमस्ते"))

        self.assertEqual(parse_instant_command("naya line").keys, ("enter",))  # type: ignore[union-attr]
        self.assertEqual(parse_instant_command("undo gara").keys, ("ctrl", "z"))  # type: ignore[union-attr]
        self.assertEqual(parse_instant_command("copy gara").keys, ("ctrl", "c"))  # type: ignore[union-attr]
        self.assertEqual(parse_instant_command("paste gara").keys, ("ctrl", "v"))  # type: ignore[union-attr]
        self.assertEqual(parse_instant_command("sabai select gara").keys, ("ctrl", "a"))  # type: ignore[union-attr]

        # Barge-in & confirmation parsers
        self.assertEqual(parse_barge_in_command("roka"), "stop")
        self.assertEqual(parse_barge_in_command("banda gara"), "stop")
        self.assertEqual(parse_barge_in_command("रोक"), "stop")
        self.assertEqual(parse_barge_in_command("parkha"), "pause")
        self.assertEqual(parse_barge_in_command("agadi badha"), "resume")

        self.assertTrue(parse_confirmation_reply("hunchha"))
        self.assertTrue(parse_confirmation_reply("allow gara"))
        self.assertTrue(parse_confirmation_reply("हुन्छ"))
        self.assertFalse(parse_confirmation_reply("nagara"))
        self.assertFalse(parse_confirmation_reply("cancel gara"))
        self.assertFalse(parse_confirmation_reply("नगर"))

    def test_runtime_barge_in_cancellation_and_voice_to_agy_routing(self) -> None:
        from skydive_agy.models import AssistantStep, DesktopAction

        cfg = AssistantConfig(
            adapter="local-vlm",
            local_vlm_url="http://127.0.0.1:11434/api",
            local_vlm_model="qwen3-vl:2b",
            local_vlm_api="ollama",
            model="gemini-helium-medium",
        )
        img = Image.new("RGB", (320, 200), (20, 30, 40))

        class _BridgeStub:
            def __init__(self) -> None:
                self.calls: list[str] = []

            def describe_frame_locally(self, image, active_window, marks, local_adapter, *, detailed: bool = False):
                return "Scene", 5

            def plan_from_ram_state(self, user_request: str, **kwargs):
                self.calls.append(user_request)
                return AssistantStep("Done.", "Done", (DesktopAction(type="move", x=50, y=50),), done=True), "gemini-helium-medium"

            def close(self) -> None:
                return None

        cancel_confirms = [0]
        stop_speaks = [0]
        bridge = _BridgeStub()
        rt = LocalGpuRealtimeRuntime(
            config=cfg,
            adapter=LocalOpenAIAdapter(cfg),
            frame_buffer=InMemoryFrameBuffer(grab_fn=lambda: img),
            dry_run=True,
            overlay=False,
            use_som=False,
            use_daemon=False,
            brain_mode="hybrid",
            agy_bridge=bridge,  # type: ignore[arg-type]
            voice_to_agy=True,
            on_stop_speaking=lambda: stop_speaks.__setitem__(0, stop_speaks[0] + 1),
            on_cancel_confirmation=lambda: cancel_confirms.__setitem__(0, cancel_confirms[0] + 1),
        )
        try:
            # 1. voice_to_agy=True routes source="voice" straight to Tier 3 even for simple commands
            r_v2a = rt.handle_command("scroll down", source="voice")
            self.assertTrue(r_v2a.ok)
            self.assertEqual(r_v2a.tier, "tier3-antigravity")
            self.assertEqual(r_v2a.escalation_reason, "voice_to_agy")
            self.assertEqual(bridge.calls, ["scroll down"])

            # Text source still uses Tier 0 reflex (not forced to AGY)
            r_txt = rt.handle_command("scroll down", source="text")
            self.assertTrue(r_txt.ok)
            self.assertEqual(r_txt.tier, "tier0-reflex")

            # Switching brain_mode to local keeps voice local too
            rt.set_brain_mode("local")
            r_loc = rt.handle_command("scroll down", source="voice")
            self.assertEqual(r_loc.tier, "tier0-reflex")
            rt.set_brain_mode("hybrid")

            # 2. Stale expected_revision aborts without executing
            stale_rev = rt.control.revision
            new_rev = rt.trigger_barge_in("user interrupted")
            self.assertGreater(new_rev, stale_rev)
            self.assertEqual(cancel_confirms[0], 1)
            self.assertEqual(stop_speaks[0], 1)
            r_stale = rt.handle_command("scroll down", expected_revision=stale_rev)
            self.assertFalse(r_stale.ok)
            self.assertEqual(r_stale.tier, "aborted")

            # 3. barge_in_and_handle resets control and runs the new command cleanly
            r_new = rt.barge_in_and_handle("scroll down", source="voice")
            self.assertTrue(r_new.ok)
            self.assertEqual(r_new.tier, "tier3-antigravity")
            self.assertEqual(cancel_confirms[0], 2)
            self.assertEqual(stop_speaks[0], 2)
        finally:
            rt.close()


if __name__ == "__main__":
    unittest.main()
