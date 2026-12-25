"""Offline unit tests for persistent full-duplex Gemini Live WS & fast Direct AGY mode."""

from __future__ import annotations

import asyncio
import json
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw

from skydive_agy.adapters.gemini_live_persistent import (
    PersistentGeminiLiveSession,
    ScreenChangeGate,
    build_persistent_setup_message,
    encode_realtime_audio,
    encode_realtime_video,
    parse_persistent_server_event,
)
from skydive_agy.config import AssistantConfig
from skydive_agy.gpu_live import InMemoryFrameBuffer, LocalGpuRealtimeRuntime
from skydive_agy.models import DesktopAction


class _FakePersistentWS:
    def __init__(self, script: list[object]) -> None:
        self._queue: asyncio.Queue[object] = asyncio.Queue()
        for item in script:
            self._queue.put_nowait(item)
        self.sent: list[dict] = []
        self.closed = False

    def push(self, item: object) -> None:
        self._queue.put_nowait(item)

    async def send(self, raw: str) -> None:
        self.sent.append(json.loads(raw))

    async def recv(self) -> str:
        item = await self._queue.get()
        if isinstance(item, Exception):
            raise item
        return str(item)

    async def close(self) -> None:
        self.closed = True


class TestScreenChangeGateAndWire(unittest.TestCase):
    def test_3tier_change_gate_and_fps_cap(self) -> None:
        img_a = Image.new("RGB", (320, 200), (20, 20, 20))
        img_b = img_a.copy()
        draw_b = ImageDraw.Draw(img_b)
        draw_b.rectangle([40, 40, 200, 140], fill=(240, 240, 240))

        # Tiny blinking caret (2x8 px on 320x200) -> filtered out by Tier 3 caret rule
        img_caret = img_a.copy()
        ImageDraw.Draw(img_caret).rectangle([10, 10, 12, 18], fill=(255, 255, 255))

        # Small distinct UI change (typed box / button state ~24x18 px) -> caught by Tier 3 cell diff
        img_small = img_a.copy()
        ImageDraw.Draw(img_small).rectangle([80, 80, 104, 98], fill=(255, 255, 255))

        gate = ScreenChangeGate(threshold=1.5, active_interval_sec=1.0, idle_interval_sec=3.0, heartbeat_sec=15.0)
        ok0, _ = gate.should_send(img_a, now=0.0, active=True)
        self.assertTrue(ok0)

        # Hard <= 1.0 FPS cap blocks immediate resend even on major change
        ok_cap, _ = gate.should_send(img_b, now=0.4, active=True)
        self.assertFalse(ok_cap)

        # Identical frame skipped even after active interval
        ok_same, _ = gate.should_send(img_a, now=1.5, active=True)
        self.assertFalse(ok_same)

        # Tiny blinking caret skipped
        ok_caret, _ = gate.should_send(img_caret, now=2.0, active=True)
        self.assertFalse(ok_caret)

        # Idle interval holds back small change until 3.0s
        ok_idle_wait, _ = gate.should_send(img_small, now=2.0, active=False)
        self.assertFalse(ok_idle_wait)

        # Active mode lets small cell change through at >= 1.0s
        ok_small, _ = gate.should_send(img_small, now=2.5, active=True)
        self.assertTrue(ok_small)

        # Broad change detected at >= 1.0s active
        ok_broad, _ = gate.should_send(img_b, now=4.0, active=True)
        self.assertTrue(ok_broad)

        # Heartbeat forces resend after 15s even if identical
        ok_hb, _ = gate.should_send(img_b, now=20.0, active=False)
        self.assertTrue(ok_hb)

    def test_setup_wire_encoders_and_parser(self) -> None:
        setup = build_persistent_setup_message(
            "models/gemini-live-1",
            resumption_handle="rh-123",
            silence_duration_ms=260,
        )["setup"]
        self.assertEqual(setup["model"], "models/gemini-live-1")
        self.assertEqual(setup["generationConfig"]["responseModalities"], ["AUDIO"])
        self.assertEqual(setup["generationConfig"]["mediaResolution"], "MEDIA_RESOLUTION_LOW")
        self.assertEqual(setup["contextWindowCompression"], {"slidingWindow": {}})
        self.assertEqual(setup["sessionResumption"], {"handle": "rh-123"})
        self.assertEqual(setup["inputAudioTranscription"], {})
        self.assertEqual(setup["outputAudioTranscription"], {})
        self.assertEqual(setup["realtimeInputConfig"]["activityHandling"], "START_OF_ACTIVITY_INTERRUPTS")
        self.assertEqual(setup["realtimeInputConfig"]["automaticActivityDetection"]["silenceDurationMs"], 260)

        audio_msg = encode_realtime_audio(b"\x01\x00\x02\x00")
        self.assertEqual(audio_msg["realtimeInput"]["audio"]["mimeType"], "audio/pcm;rate=16000")

        img = Image.new("RGB", (1920, 1080), (10, 20, 30))
        vid_msg = encode_realtime_video(img, max_width=1280, quality=70)
        self.assertEqual(vid_msg["realtimeInput"]["video"]["mimeType"], "image/jpeg")

        ev = parse_persistent_server_event(
            json.dumps(
                {
                    "sessionResumptionUpdate": {"resumable": True, "newHandle": "tok-new"},
                    "toolCallCancellation": {"ids": ["c-99"]},
                    "serverContent": {
                        "inputTranscription": {"text": "open notepad"},
                        "outputTranscription": {"text": "Opening Notepad."},
                    },
                }
            )
        )
        self.assertEqual(ev.input_transcription, "open notepad")
        self.assertEqual(ev.base.text_deltas, ("Opening Notepad.",))
        self.assertEqual(ev.resumption_handle, "tok-new")
        self.assertTrue(ev.resumable)
        self.assertEqual(ev.cancelled_call_ids, ("c-99",))


class TestPersistentSessionAndFastAgy(unittest.TestCase):
    def test_persistent_multi_turn_resumption_dedupe_inline_video_and_header_auth(self) -> None:
        raw_key = "AIzaTEST_HEADER_ONLY_KEY_123456789"
        img = Image.new("RGB", (320, 180), (15, 25, 35))
        fb = InMemoryFrameBuffer(grab_fn=lambda: img)

        headers_seen: list[dict] = []
        urls_seen: list[str] = []
        ws1 = _FakePersistentWS([json.dumps({"setupComplete": {}})])
        ws2 = _FakePersistentWS(
            [
                json.dumps({"setupComplete": {}}),
                json.dumps(
                    {
                        "toolCall": {
                            "functionCalls": [
                                {"id": "call-dup", "name": "desktop_action", "args": {"type": "click", "x": 10, "y": 20}}
                            ]
                        }
                    }
                ),
                json.dumps({"serverContent": {"outputTranscription": {"text": "Resumed ok."}, "turnComplete": True}}),
            ]
        )
        sockets = [ws1, ws2]

        async def _ws_conn(url: str, headers: dict) -> _FakePersistentWS:
            urls_seen.append(url)
            headers_seen.append(dict(headers))
            return sockets.pop(0)

        exec_calls: list[str] = []
        agent_texts: list[str] = []
        interrupted_hits: list[bool] = []
        stopped_player: list[bool] = []

        class _FakePlayer:
            def write(self, _b: bytes) -> bool:
                return True

            def stop(self) -> None:
                stopped_player.append(True)

        sess = PersistentGeminiLiveSession(
            AssistantConfig(live_ws_model="models/gemini-live-1"),
            execute_action=lambda a: (exec_calls.append(f"{a.type}({a.x},{a.y})"), (True, "clicked"))[1],
            frame_buffer=fb,
            api_key=raw_key,
            enable_mic=False,
            play_audio=False,
            audio_player=_FakePlayer(),
            on_agent_text=agent_texts.append,
            on_interrupted=lambda: interrupted_hits.append(True),
            ws_connect=_ws_conn,
        )
        try:
            self.assertTrue(sess.start(wait_sec=3.0))
            # Auth strictly in header, NEVER in URL query string
            self.assertNotIn(raw_key, urls_seen[0])
            self.assertEqual(headers_seen[0].get("x-goog-api-key"), raw_key)

            # Turn 1 + tool call + inline post-action JPEG + resumption handle + interrupt
            self.assertTrue(sess.send_text("Click button"))
            ws1.push(json.dumps({"sessionResumptionUpdate": {"resumable": True, "newHandle": "handle-v2"}}))
            ws1.push(
                json.dumps(
                    {
                        "toolCall": {
                            "functionCalls": [
                                {"id": "call-dup", "name": "desktop_action", "args": {"type": "click", "x": 10, "y": 20}}
                            ]
                        }
                    }
                )
            )
            ws1.push(json.dumps({"serverContent": {"outputTranscription": {"text": "First."}, "turnComplete": True}}))
            ws1.push(json.dumps({"serverContent": {"interrupted": True}}))

            # Turn 2 on SAME socket (connect_count stays 1)
            self.assertTrue(sess.send_text("Second turn"))
            ws1.push(json.dumps({"serverContent": {"outputTranscription": {"text": "Second."}, "turnComplete": True}}))

            import time

            deadline = time.perf_counter() + 3.0
            while time.perf_counter() < deadline and "Second." not in agent_texts:
                time.sleep(0.02)

            self.assertEqual(sess.stats().connect_count, 1)
            self.assertEqual(exec_calls, ["click(10,20)"])
            self.assertTrue(stopped_player)
            self.assertTrue(interrupted_hits)

            # Verify inline post-action realtimeInput.video preceded toolResponse on ws1
            kinds = [
                "video" if ("realtimeInput" in m and "video" in m["realtimeInput"]) else ("toolResponse" if "toolResponse" in m else "other")
                for m in ws1.sent
            ]
            tr_idx = kinds.index("toolResponse")
            self.assertEqual(kinds[tr_idx - 1], "video")

            # Trigger goAway rotation -> ws2 connects with resumption handle & skips duplicate call-dup
            ws1.push(json.dumps({"goAway": {"timeLeft": "1s"}}))
            deadline2 = time.perf_counter() + 3.0
            while time.perf_counter() < deadline2 and "Resumed ok." not in agent_texts:
                time.sleep(0.02)

            self.assertEqual(sess.stats().connect_count, 2)
            self.assertEqual(ws2.sent[0]["setup"]["sessionResumption"], {"handle": "handle-v2"})
            # Dedupe MUST prevent re-executing call-dup!
            self.assertEqual(exec_calls, ["click(10,20)"])
            self.assertIn("Resumed ok.", agent_texts)
        finally:
            sess.stop()

    def test_persistent_action_safety_gate_and_fast_reflexes_in_agy(self) -> None:
        img = Image.new("RGB", (640, 360), (0, 0, 0))

        # 1. Headless persistent live action fails closed on high-risk action
        rt_blk = LocalGpuRealtimeRuntime(
            frame_buffer=InMemoryFrameBuffer(grab_fn=lambda: img),
            dry_run=True,
            overlay=False,
            use_daemon=False,
            confirm_callback=None,
        )
        try:
            ok, note = rt_blk.execute_persistent_live_action(
                DesktopAction(type="open_app", app_name="powershell.exe"),
                command_hint="open shell",
            )
            self.assertFalse(ok)
            self.assertTrue(note)
        finally:
            rt_blk.close()

        # 2. Target window mismatch rejected (ignoring Skydive HUD title)
        rt_win = LocalGpuRealtimeRuntime(
            frame_buffer=InMemoryFrameBuffer(grab_fn=lambda: img),
            dry_run=True,
            overlay=False,
            use_daemon=False,
            external_window_provider=lambda: (555, "Notepad"),
            allow_read_only_uia_in_dry_run=True,
        )
        try:
            with patch("skydive_agy.gpu_live.get_active_window_title", return_value="Skydive-AGY Assistant"):
                ok_w, note_w = rt_win.execute_persistent_live_action(
                    DesktopAction(type="click", x=20, y=30, target_window="Calculator"),
                    command_hint="click seven",
                )
            self.assertFalse(ok_w)
            self.assertIn("Notepad", note_w)
        finally:
            rt_win.close()

        # 3. allow_fast_reflexes_in_agy keeps Tier 0 <50ms in antigravity mode without touching AGY bridge
        class _FailIfCalledBridge:
            def plan_from_ram_state(self, *args, **kwargs):
                raise AssertionError("Tier 3 AGY bridge should NOT be called for instant reflex!")

        rt_fast = LocalGpuRealtimeRuntime(
            frame_buffer=InMemoryFrameBuffer(grab_fn=lambda: img),
            dry_run=True,
            overlay=False,
            use_daemon=False,
            brain_mode="antigravity",
            agy_bridge=_FailIfCalledBridge(),  # type: ignore[arg-type]
            use_local_caption_for_agy=False,
            allow_fast_reflexes_in_agy=True,
        )
        try:
            res = rt_fast.handle_command("scroll down")
            self.assertTrue(res.ok)
            self.assertEqual(res.tier, "tier0-reflex")
            self.assertEqual(res.vlm_ms, 0)
        finally:
            rt_fast.close()


if __name__ == "__main__":
    unittest.main()
