"""Offline mocked unit tests for Gemini Live WebSocket and WebRTC transports."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import sys
import unittest
import urllib.error
import urllib.parse
from unittest.mock import patch

import numpy as np
from PIL import Image

import run_gpu_live
from skydive_agy.adapters.gemini_auth import resolve_gemini_api_key
from skydive_agy.adapters.agy_cli import ModelUnavailableError
from skydive_agy.adapters.gemini_live_webrtc import (
    SUPPORTED_WEBRTC_MODELS,
    GeminiLiveWebRTCAdapter,
    _normalize_ice_foundations,
    build_create_interaction_payload,
    check_webrtc_dependencies,
    normalize_webrtc_model_name,
    parse_webrtc_datachannel_event,
)
from skydive_agy.adapters.gemini_live_ws import (
    DEFAULT_LIVE_WS_MODEL,
    GEMINI_LIVE_WS_URL,
    PCM_INPUT_SAMPLE_RATE,
    PCM_OUTPUT_SAMPLE_RATE,
    GeminiLiveWebSocketAdapter,
    LiveFrameRateLimiter,
    build_setup_message,
    clamp_live_fps,
    encode_jpeg_frame_message,
    encode_pcm16_audio_message,
    float32_to_pcm16le,
    parse_live_server_event,
    run_live_session,
)
from skydive_agy.config import AssistantConfig
from skydive_agy.gpu_live import InMemoryFrameBuffer, LocalGpuRealtimeRuntime
from skydive_agy.models import AssistantStep, DesktopAction
from skydive_agy.ui.hud import (
    CLOUD_LIVE_PRIVACY_WARNING,
    CLOUD_LIVE_WEBRTC_BADGE,
    CLOUD_LIVE_WS_BADGE,
    FloatingHUD,
)


class _FakeWS:
    def __init__(self, incoming: list[object]) -> None:
        self._incoming = list(incoming)
        self.sent: list[dict] = []
        self.closed = False

    async def send(self, payload: str) -> None:
        self.sent.append(json.loads(payload))

    async def recv(self) -> str:
        item = self._incoming.pop(0)
        if isinstance(item, Exception):
            raise item
        return str(item)

    async def close(self) -> None:
        self.closed = True


class _FakeHttpResponse:
    def __init__(self, body: dict | str) -> None:
        raw = json.dumps(body) if isinstance(body, dict) else body
        self._raw = raw.encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> _FakeHttpResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


class _FakeWebRTCPeer:
    def __init__(self, incoming: list[object]) -> None:
        self._incoming = list(incoming)
        self.sent: list[dict] = []
        self.closed = False
        self.answer_sdp = ""

    async def create_offer_sdp(self) -> str:
        return "v=0\r\no=- 1 1 IN IP4 127.0.0.1\r\ns=skydive-offer\r\n"

    async def set_answer_sdp(self, answer_sdp: str) -> None:
        self.answer_sdp = answer_sdp

    async def send_event(self, payload: dict) -> None:
        self.sent.append(payload)

    async def recv_event(self, timeout_sec: float = 15.0) -> str | None:
        if not self._incoming:
            return None
        item = self._incoming.pop(0)
        if isinstance(item, Exception):
            raise item
        return str(item)

    async def close(self) -> None:
        self.closed = True


class TestGeminiKeyResolution(unittest.TestCase):
    def test_explicit_key_and_process_overrides(self) -> None:
        with patch.dict(os.environ, {"GEMINI_API_KEY": " process-key "}):
            self.assertEqual(resolve_gemini_api_key(" override "), "override")
            self.assertEqual(resolve_gemini_api_key(""), "")
            self.assertEqual(resolve_gemini_api_key(), "process-key")
            os.environ["GEMINI_API_KEY"] = ""
            self.assertEqual(resolve_gemini_api_key(), "")

    @unittest.skipUnless(sys.platform == "win32", "Windows user environment")
    def test_saved_key_after_launcher_started(self) -> None:
        import winreg

        with patch.dict(os.environ), patch("winreg.OpenKey"), patch("winreg.QueryValueEx") as read:
            os.environ.pop("GEMINI_API_KEY", None)
            read.return_value = (" saved-key ", winreg.REG_SZ)
            for adapter in (GeminiLiveWebSocketAdapter, GeminiLiveWebRTCAdapter):
                self.assertEqual(adapter(AssistantConfig())._api_key, "saved-key")
            self.assertNotIn("GEMINI_API_KEY", os.environ)
            read.side_effect = FileNotFoundError
            self.assertEqual(resolve_gemini_api_key(), "")


class TestGeminiLiveWebSocketUpgrades(unittest.TestCase):
    def test_default_model_modalities_and_tool_declarations(self) -> None:
        self.assertEqual(DEFAULT_LIVE_WS_MODEL, "models/gemini-live-1")
        self.assertTrue(GEMINI_LIVE_WS_URL.endswith(".GenerativeService.BidiGenerateContent"))
        s_text = build_setup_message()
        self.assertEqual(s_text["setup"]["model"], "models/gemini-live-1")
        self.assertEqual(s_text["setup"]["generationConfig"]["responseModalities"], ["TEXT"])
        self.assertIn("UNTRUSTED DATA", s_text["setup"]["systemInstruction"]["parts"][0]["text"])
        self.assertEqual(s_text["setup"]["tools"][0]["functionDeclarations"][0]["name"], "desktop_action")

        s_both = build_setup_message("gemini-live-1", response_modalities=("AUDIO", "TEXT"))
        self.assertEqual(s_both["setup"]["model"], "models/gemini-live-1")
        self.assertEqual(s_both["setup"]["generationConfig"]["responseModalities"], ["AUDIO", "TEXT"])

        s_audio = build_setup_message("models/gemini-live-1", response_modalities=("AUDIO",))
        self.assertEqual(s_audio["setup"]["generationConfig"]["responseModalities"], ["AUDIO"])
        self.assertEqual(s_audio["setup"]["outputAudioTranscription"], {})

        ad_no_audio = GeminiLiveWebSocketAdapter(
            AssistantConfig(live_ws_model="models/gemini-live-1", live_audio=False),
            api_key="fake-key",
        )
        ad_with_audio = GeminiLiveWebSocketAdapter(
            AssistantConfig(live_ws_model="models/gemini-live-1", live_audio=True),
            api_key="fake-key",
        )
        self.assertEqual(ad_no_audio.response_modalities, ("AUDIO",))
        self.assertEqual(ad_with_audio.response_modalities, ("AUDIO",))

        tr_ev = parse_live_server_event(
            json.dumps({"serverContent": {"outputTranscription": {"text": "TEST BUTTON 42"}}})
        )
        self.assertEqual(tr_ev.text_deltas, ("TEST BUTTON 42",))

        with self.assertRaises(ValueError):
            build_setup_message(response_modalities=("VIDEO",))
        with self.assertRaises(ModelUnavailableError):
            build_setup_message("")

    def test_pcm_audio_encoding_jpeg_and_fps_limiter(self) -> None:
        pcm = float32_to_pcm16le(np.array([-1.5, 0.0, 1.0], dtype=np.float32))
        self.assertEqual(len(pcm), 6)
        msg = encode_pcm16_audio_message(pcm)
        chunk = msg["realtimeInput"]["mediaChunks"][0]
        self.assertEqual(chunk["mimeType"], f"audio/pcm;rate={PCM_INPUT_SAMPLE_RATE}")
        self.assertEqual(base64.b64decode(chunk["data"]), pcm)
        with self.assertRaises(ValueError):
            encode_pcm16_audio_message(b"\x00\x01\x02")

        img = Image.new("RGB", (1920, 1080), (12, 34, 56))
        jmsg = encode_jpeg_frame_message(img, max_width=1280, quality=70)
        jbytes = base64.b64decode(jmsg["realtimeInput"]["mediaChunks"][0]["data"])
        with Image.open(io.BytesIO(jbytes)) as decoded:
            self.assertEqual(decoded.width, 1280)

        self.assertEqual(clamp_live_fps(4.0), 1.0)
        self.assertEqual(clamp_live_fps(0.5), 0.5)
        with self.assertRaises(ValueError):
            clamp_live_fps(0.0)

        limiter = LiveFrameRateLimiter(max_fps=5.0)
        self.assertEqual(limiter.max_fps, 1.0)
        self.assertIsNotNone(limiter.encode_if_due(img, now=10.0))
        self.assertIsNone(limiter.encode_if_due(img, now=10.4))
        self.assertIsNotNone(limiter.encode_if_due(img, now=11.0))

    def test_ws_audio_output_goaway_reconnect_and_abort(self) -> None:
        out_pcm = b"\x10\x00\x20\x00"
        ev = parse_live_server_event(
            json.dumps(
                {
                    "goAway": {"timeLeft": "2s"},
                    "serverContent": {
                        "interrupted": True,
                        "modelTurn": {
                            "parts": [
                                {"text": "Hi"},
                                {
                                    "inlineData": {
                                        "mimeType": "audio/pcm;rate=24000",
                                        "data": base64.b64encode(out_pcm).decode("ascii"),
                                    }
                                },
                            ]
                        },
                    },
                }
            )
        )
        self.assertTrue(ev.go_away)
        self.assertEqual(ev.go_away_time_left, "2s")
        self.assertTrue(ev.interrupted)
        self.assertEqual(ev.audio_chunks, (out_pcm,))

        # Reconnect on GoAway before turnComplete
        ws1 = _FakeWS([json.dumps({"goAway": {"timeLeft": "1s"}})])
        ws2 = _FakeWS(
            [
                json.dumps({"setupComplete": {}}),
                json.dumps(
                    {
                        "serverContent": {
                            "modelTurn": {
                                "parts": [
                                    {"text": "Recovered."},
                                    {
                                        "inlineData": {
                                            "mimeType": "audio/pcm;rate=24000",
                                            "data": base64.b64encode(out_pcm).decode("ascii"),
                                        }
                                    },
                                ]
                            },
                            "turnComplete": True,
                        }
                    }
                ),
            ]
        )
        audio_seen: list[tuple[bytes, int]] = []
        img = Image.new("RGB", (320, 180), (0, 0, 0))

        async def _reconnect():
            return ws2

        texts = asyncio.run(
            run_live_session(
                ws=ws1,
                user_prompt="Hello",
                initial_image=img,
                execute_action=lambda a: (True, "ok"),
                response_modalities=("AUDIO", "TEXT"),
                audio_chunks_in=(b"\x01\x00\x02\x00",),
                on_audio=lambda b, sr: audio_seen.append((b, sr)),
                reconnect_fn=_reconnect,
            )
        )
        self.assertTrue(ws1.closed)
        self.assertEqual(texts, ["Recovered."])
        self.assertEqual(audio_seen, [(out_pcm, PCM_OUTPUT_SAMPLE_RATE)])
        self.assertIn("setup", ws2.sent[0])
        self.assertEqual(ws2.sent[2]["realtimeInput"]["mediaChunks"][0]["mimeType"], "audio/pcm;rate=16000")

        # Abort tears down cleanly
        ws_abort = _FakeWS([json.dumps({"setupComplete": {}})])
        interrupted_flag: list[bool] = []
        asyncio.run(
            run_live_session(
                ws=ws_abort,
                user_prompt="Stop",
                initial_image=img,
                execute_action=lambda a: (True, "ok"),
                on_interrupted=lambda: interrupted_flag.append(True),
                should_abort=lambda: True,
            )
        )
        self.assertTrue(ws_abort.closed)
        self.assertEqual(interrupted_flag, [True])

    def test_ws_model_unavailable_and_key_redaction(self) -> None:
        fake_key = "test-key-never-leak"
        cfg = AssistantConfig(live_ws_model="gemini-live-bad")
        ad = GeminiLiveWebSocketAdapter(cfg, api_key=fake_key)
        ws_err = _FakeWS([json.dumps({"error": f"Model not found: {fake_key}"})])

        async def _ws_conn(_url: str) -> _FakeWS:
            self.assertEqual(_url, GEMINI_LIVE_WS_URL)
            return ws_err

        with self.assertRaises(ModelUnavailableError) as caught:
            ad.plan_step_from_image(
                "look",
                Image.new("RGB", (64, 64), (0, 0, 0)),
                ws_connect=_ws_conn,
            )
        self.assertNotIn(fake_key, str(caught.exception))


class TestGeminiLiveWebRTC(unittest.TestCase):
    def test_missing_ice_foundations_preserve_existing_candidates(self) -> None:
        original = "a=candidate:abc 1 udp 123 192.0.2.1 10000 typ host\r\n"
        for protocol in ("udp", "tcp", "ssltcp"):
            suffix = f" 1 {protocol} 123 192.0.2.2 443 typ host\r\n"
            fixed = _normalize_ice_foundations(original + "a=candidate:" + suffix)
            self.assertEqual(fixed, original + "a=candidate:g1" + suffix)

    def test_live_1_datachannel_turn(self) -> None:
        peer = _FakeWebRTCPeer([
            json.dumps({"event_type": "interaction.connected"}),
            json.dumps({"event_type": "interaction.status_update", "status": "idle"}),
            json.dumps({"event_type": "interaction.status_update", "status": "in_progress"}),
            json.dumps({"event_type": "output.transcript.delta", "text": "Re", "transcription_type": "interim"}),
            json.dumps({"event_type": "output.transcript.delta", "text": "Ready.", "transcription_type": "final"}),
            json.dumps({"event_type": "interaction.status_update", "status": "idle"}),
            AssertionError("Should stop on idle after a response"),
        ])
        adapter = GeminiLiveWebRTCAdapter(
            AssistantConfig(), api_key="fake-key", peer_factory=lambda _img, _fps: peer,
        )
        with (
            patch.object(adapter, "create_interaction", return_value="id"),
            patch.object(adapter, "mint_ephemeral_token", return_value="auth_tokens/short"),
            patch.object(adapter, "exchange_sdp", return_value="v=0"),
            patch.object(adapter, "revoke_ephemeral_token") as revoke,
        ):
            step = adapter.plan_step_from_image("ready?", Image.new("RGB", (64, 64)))
        self.assertEqual(step.spoken_response, "Ready.")
        self.assertEqual(peer.sent[0], {"event_type": "input", "content": [{"type": "text", "text": "ready?"}]})
        revoke.assert_called_once_with("id", "auth_tokens/short")

    def test_model_validation_and_payload_store_false(self) -> None:
        self.assertEqual(SUPPORTED_WEBRTC_MODELS, ("gemini-live-1", "gemini-live-duplex-1"))
        self.assertEqual(normalize_webrtc_model_name("models/gemini-live-duplex-1"), "gemini-live-duplex-1")
        with self.assertRaises(ModelUnavailableError):
            normalize_webrtc_model_name("gemini-2.0-flash-live-001")

        body = build_create_interaction_payload("gemini-live-duplex-1", response_modalities=("AUDIO", "TEXT"))
        self.assertEqual(body["model"], "gemini-live-duplex-1")
        self.assertIs(body["store"], False)
        self.assertIsInstance(body["system_instruction"], str)
        self.assertIn("UNTRUSTED DATA", body["system_instruction"])
        self.assertEqual(body["response_modalities"], ["audio", "text"])
        self.assertEqual(body["tools"][0]["type"], "function")
        self.assertEqual(body["tools"][0]["name"], "desktop_action")
        self.assertEqual(body["tools"][0]["parameters"]["type"], "object")
        self.assertEqual(
            GeminiLiveWebRTCAdapter(
                AssistantConfig(live_ws_model="gemini-live-1", live_audio=False),
                api_key="fake-key",
            ).response_modalities,
            ("AUDIO",),
        )

    def test_webrtc_3step_handshake_ephemeral_token_isolation_and_cleanup(self) -> None:
        raw_api_key = "AIzaRAW_KEY_MUST_NOT_ENTER_SDP_123456"
        ephemeral = "auth_tokens/eph_tok_short_lived_999"
        requests_seen: list[tuple[str, dict, dict]] = []

        def _fake_urlopen(req, timeout=20.0):
            headers = {k.lower(): v for k, v in req.header_items()}
            payload = json.loads(req.data.decode("utf-8")) if req.data else {}
            requests_seen.append((req.full_url, headers, payload))
            if req.full_url.endswith("/interactions"):
                return _FakeHttpResponse({"id": "int-42"})
            if req.full_url.endswith("/interactions/int-42/auth_tokens"):
                return _FakeHttpResponse({"auth_token": ephemeral})
            if urllib.parse.urlsplit(req.full_url).path.endswith("/interactions/int-42:webrtc"):
                return _FakeHttpResponse({"answer_sdp": "v=0\r\ns=skydive-answer\r\n"})
            if req.get_method() == "DELETE" and req.full_url.endswith("/interactions/int-42/" + ephemeral):
                return _FakeHttpResponse({"status": "completed"})
            raise AssertionError(f"Unexpected URL: {req.full_url}")

        peer = _FakeWebRTCPeer(
            [
                json.dumps({"type": "transcript", "text": "Clicking ok."}),
                json.dumps(
                    {
                        "event_type": "function_call",
                        "call_id": "call-7",
                        "name": "desktop_action",
                        "args": {"type": "click", "x": 100, "y": 200, "label": "OK"},
                    }
                ),
                json.dumps({"type": "interaction.complete"}),
            ]
        )
        cfg = AssistantConfig(live_ws_model="gemini-live-duplex-1", live_audio=True, live_fps=3.0)
        ad = GeminiLiveWebRTCAdapter(
            cfg,
            api_key=raw_api_key,
            urlopen=_fake_urlopen,
            peer_factory=lambda _img, _fps: peer,
        )
        self.assertEqual(ad.live_fps, 1.0)
        self.assertTrue(ad.health_check().ready)

        executed: list[str] = []
        step = ad.plan_step_from_image(
            "click OK",
            Image.new("RGB", (640, 360), (0, 0, 0)),
            execute_action=lambda a: (executed.append(f"{a.type}({a.x},{a.y})"), (True, "ok"))[1],
        )
        self.assertEqual(step.spoken_response, "Clicking ok.")
        self.assertEqual(executed, ["click(100,200)"])
        self.assertTrue(peer.closed)
        self.assertEqual(peer.sent[0]["event_type"], "function_result")
        self.assertEqual(peer.sent[0]["call_id"], "call-7")
        self.assertEqual(peer.sent[-2], {"event_type": "interaction.complete"})
        self.assertEqual(peer.sent[-1], {"event_type": "interaction.disconnect"})

        # Verify 3-step handshake + strict key isolation
        self.assertTrue(requests_seen[0][0].endswith("/v1beta/interactions"))
        self.assertIs(requests_seen[0][2]["store"], False)
        self.assertEqual(requests_seen[0][2]["input_mode"], "silent")
        self.assertEqual(requests_seen[0][2]["input"], "click OK")
        self.assertEqual(requests_seen[0][1]["x-goog-api-key"], raw_api_key)

        self.assertTrue(requests_seen[1][0].endswith("/v1beta/interactions/int-42/auth_tokens"))
        self.assertEqual(requests_seen[1][1]["x-goog-api-key"], raw_api_key)

        sdp_url, sdp_headers, sdp_body = requests_seen[2]
        parts = urllib.parse.urlsplit(sdp_url)
        self.assertEqual(parts.path, "/v1beta/interactions/int-42:webrtc")
        self.assertEqual(urllib.parse.parse_qs(parts.query), {"auth_token": [ephemeral]})
        self.assertNotIn("authorization", sdp_headers)
        self.assertNotIn(raw_api_key, sdp_url)
        self.assertEqual(sdp_body, {"offer_sdp": "v=0\r\no=- 1 1 IN IP4 127.0.0.1\r\ns=skydive-offer\r\n"})
        self.assertEqual(peer.answer_sdp, "v=0\r\ns=skydive-answer\r\n")
        self.assertNotIn("x-goog-api-key", sdp_headers)
        self.assertNotIn(raw_api_key, json.dumps(sdp_headers))
        self.assertNotIn(raw_api_key, json.dumps(sdp_body))

        self.assertTrue(requests_seen[3][0].endswith("/v1beta/interactions/int-42/" + ephemeral))
        self.assertEqual(requests_seen[3][1]["x-goog-api-key"], raw_api_key)

    def test_token_is_hidden_on_failure_and_quota_is_distinct(self) -> None:
        def fail(req, timeout):
            body = io.BytesIO(b'{"error":{"message":"Please retry in 20h52m or upgrade"}}')
            raise urllib.error.HTTPError(req.full_url, status, "failed", {}, body)

        adapter = GeminiLiveWebRTCAdapter(AssistantConfig(), api_key="fake-key", urlopen=fail)
        for status in (400, 401, 403, 429, 500):
            with self.subTest(status=status), self.assertRaises(RuntimeError) as caught:
                adapter.exchange_sdp("id", "auth_tokens/secret123", "offer")
            message = str(caught.exception)
            self.assertNotIn("secret123", message)
            self.assertIn(str(status), message)
            if status == 429:
                self.assertIn("rate limit", message)
                self.assertIn("20h52m", message)

    def test_webrtc_cleanup_on_error_and_missing_key_or_dep(self) -> None:
        raw_api_key = "AIzaERR_TEST_KEY_9876543210123456"
        closed_rest: list[str] = []

        def _fake_urlopen(req, timeout=20.0):
            if req.full_url.endswith("/interactions"):
                return _FakeHttpResponse({"id": "int-err"})
            if req.full_url.endswith("/auth_tokens"):
                return _FakeHttpResponse({"token": "eph-err"})
            if urllib.parse.urlsplit(req.full_url).path.endswith(":webrtc"):
                return _FakeHttpResponse({"answer_sdp": "v=0\r\n"})
            if req.get_method() == "DELETE" and req.full_url.endswith("/auth_tokens/eph-err"):
                closed_rest.append(req.full_url)
                return _FakeHttpResponse({})
            raise AssertionError(req.full_url)

        peer = _FakeWebRTCPeer([json.dumps({"type": "error", "error": "model not found"})])
        ad = GeminiLiveWebRTCAdapter(
            AssistantConfig(live_ws_model="gemini-live-1"),
            api_key=raw_api_key,
            urlopen=_fake_urlopen,
            peer_factory=lambda _img, _fps: peer,
        )
        with self.assertRaises(ModelUnavailableError):
            ad.plan_step_from_image("test", Image.new("RGB", (64, 64), (0, 0, 0)))
        self.assertTrue(peer.closed)
        self.assertEqual(len(closed_rest), 1)

        # Missing API key degrades cleanly
        with patch.dict("os.environ", {"GEMINI_API_KEY": ""}, clear=False):
            h_nokey = GeminiLiveWebRTCAdapter(AssistantConfig(live_ws_model="gemini-live-1"), api_key="").health_check()
            self.assertFalse(h_nokey.ready)
            self.assertFalse(h_nokey.uses_existing_agy_quota)

        # Missing optional aiortc never crashes health_check
        with patch("skydive_agy.adapters.gemini_live_webrtc.importlib.util.find_spec", return_value=None):
            ok, msg = check_webrtc_dependencies()
            self.assertFalse(ok)
            self.assertIn("aiortc", msg)
            h_nodep = GeminiLiveWebRTCAdapter(AssistantConfig(live_ws_model="gemini-live-1"), api_key="fake-key").health_check()
            self.assertFalse(h_nodep.ready)
            self.assertIn("aiortc", h_nodep.details)

        parsed = parse_webrtc_datachannel_event(json.dumps({"type": "interrupted"}))
        self.assertTrue(parsed.interrupted)


class TestLiveRuntimeSafetyAndHud(unittest.TestCase):
    def test_cloud_live_safety_confirm_callback_target_window_and_barge_in(self) -> None:
        img = Image.new("RGB", (640, 480), (10, 10, 10))

        class _FakeLiveAdapter:
            def __init__(self, actions: list[DesktopAction], *, trigger_barge: bool = False) -> None:
                self._actions = actions
                self._trigger_barge = trigger_barge
                self.aborted_seen = False

            def health_check(self):
                from skydive_agy.adapters.base import AdapterHealth

                return AdapterHealth("fake-live", True, True, False, "ok")

            def plan_step_from_image(
                self,
                user_request,
                image,
                *,
                execute_action=None,
                on_audio=None,
                on_interrupted=None,
                should_abort=None,
            ):
                if on_audio is not None:
                    on_audio(b"\x01\x00\x02\x00", 24000)
                if self._trigger_barge and should_abort is not None and should_abort():
                    self.aborted_seen = True
                    if on_interrupted is not None:
                        on_interrupted()
                    return AssistantStep("Aborted", "Aborted", (), done=True)
                for act in self._actions:
                    if execute_action is not None:
                        execute_action(act)
                return AssistantStep("Done", "Done", tuple(self._actions), done=True)

        # 1. Headless mode (confirm_callback=None) fails closed on consequential action
        privacy_seen: list[str] = []
        rt_headless = LocalGpuRealtimeRuntime(
            frame_buffer=InMemoryFrameBuffer(grab_fn=lambda: img),
            dry_run=True,
            overlay=False,
            use_daemon=False,
            live_transport="ws",
            live_adapter=_FakeLiveAdapter([DesktopAction(type="open_app", app_name="powershell.exe")]),
            on_privacy_notice=privacy_seen.append,
        )
        try:
            r_blk = rt_headless.handle_command("open shell")
            self.assertFalse(r_blk.ok)
            self.assertTrue(r_blk.blocked_high_risk)
            self.assertEqual(r_blk.tier, "tier-live-ws")
            self.assertEqual(len(privacy_seen), 1)
            self.assertIn("Unpaid/Free Tier", privacy_seen[0])
            # Privacy warning is emitted only once per runtime
            rt_headless.handle_command("open shell again")
            self.assertEqual(len(privacy_seen), 1)
        finally:
            rt_headless.close()

        # 2. HUD mode confirm_callback Allow vs Deny
        decisions = iter([False, True])
        prompts_seen: list[str] = []

        def _confirm(action, verdict):
            prompts_seen.append(f"{action.type}:{verdict.risk_level}")
            return next(decisions)

        rt_hud = LocalGpuRealtimeRuntime(
            frame_buffer=InMemoryFrameBuffer(grab_fn=lambda: img),
            dry_run=True,
            overlay=False,
            use_daemon=False,
            live_transport="webrtc",
            live_adapter=_FakeLiveAdapter([DesktopAction(type="click", x=40, y=50, label="Delete file")]),
            confirm_callback=_confirm,
        )
        try:
            r_deny = rt_hud.handle_command("delete item")
            self.assertFalse(r_deny.ok)
            self.assertTrue(r_deny.blocked_high_risk)
            self.assertEqual(r_deny.executed, ())

            r_allow = rt_hud.handle_command("delete item")
            self.assertTrue(r_allow.ok)
            self.assertEqual(r_allow.executed, ("click(40,50)",))
            self.assertEqual(len(prompts_seen), 2)
        finally:
            rt_hud.close()

        # 3. Ignore "Skydive-AGY Assistant" focus and block mismatched target_window
        rt_win = LocalGpuRealtimeRuntime(
            frame_buffer=InMemoryFrameBuffer(grab_fn=lambda: img),
            dry_run=True,
            overlay=False,
            use_daemon=False,
            live_transport="ws",
            live_adapter=_FakeLiveAdapter(
                [DesktopAction(type="click", x=20, y=30, target_window="Calculator")]
            ),
            external_window_provider=lambda: (777, "Notepad"),
            allow_read_only_uia_in_dry_run=True,
        )
        try:
            with patch("skydive_agy.gpu_live.get_active_window_title", return_value="Skydive-AGY Assistant"):
                r_win = rt_win.handle_command("click seven")
            self.assertFalse(r_win.ok)
            self.assertIn("Notepad", r_win.error)
            self.assertNotIn("Skydive-AGY Assistant", r_win.error)
        finally:
            rt_win.close()

        # 4. Barge-in stops live PCM audio player cleanly
        rt_barge = LocalGpuRealtimeRuntime(
            frame_buffer=InMemoryFrameBuffer(grab_fn=lambda: img),
            dry_run=True,
            overlay=False,
            use_daemon=False,
            live_transport="ws",
            live_audio=True,
            live_adapter=_FakeLiveAdapter([], trigger_barge=True),
        )
        stopped_audio: list[bool] = []

        class _FakePlayer:
            sample_rate = 24000

            def write(self, pcm: bytes) -> bool:
                return True

            def stop(self) -> None:
                stopped_audio.append(True)

        rt_barge._live_audio_player = _FakePlayer()  # type: ignore[assignment]
        try:
            rt_barge.trigger_barge_in("stop test")
            self.assertTrue(stopped_audio)
            self.assertTrue(rt_barge.control.stopped)
        finally:
            rt_barge.close()

    def test_hud_badges_privacy_banner_and_cli_flags(self) -> None:
        args_def = run_gpu_live.parse_args([])
        self.assertEqual(args_def.live_transport, "local")
        self.assertEqual(args_def.live_model, "gemini-live-1")
        self.assertFalse(args_def.live_audio)
        self.assertEqual(args_def.live_fps, 1.0)

        err_buf = io.StringIO()
        with patch("sys.stderr", err_buf):
            rc = run_gpu_live.main(["--live-fps", "0", "--check"])
        self.assertEqual(rc, 2)

        hud = FloatingHUD(
            on_submit=lambda _t: None,
            on_mic=lambda: None,
            on_pause_toggle=lambda: None,
            on_stop=lambda: None,
            withdraw=True,
            register_hotkey=False,
            live_transport="ws",
        )
        try:
            self.assertEqual(hud.cloud_live_label.cget("text"), CLOUD_LIVE_WS_BADGE)
            self.assertTrue(hud.maybe_show_cloud_privacy_banner("ws"))
            self.assertFalse(hud.maybe_show_cloud_privacy_banner("ws"))
            hud._apply_live_transport_ui("webrtc")
            self.assertEqual(hud.cloud_live_label.cget("text"), CLOUD_LIVE_WEBRTC_BADGE)
            self.assertIn("Unpaid/Free Tier", CLOUD_LIVE_PRIVACY_WARNING)
        finally:
            hud.close()

    def test_runtime_set_live_transport_hud_switcher_and_launchers(self) -> None:
        from pathlib import Path

        img = Image.new("RGB", (320, 180), (0, 0, 0))
        rt = LocalGpuRealtimeRuntime(
            frame_buffer=InMemoryFrameBuffer(grab_fn=lambda: img),
            dry_run=True,
            overlay=False,
            use_daemon=False,
            live_transport="local",
            live_adapter=object(),
        )
        try:
            self.assertEqual(rt.set_live_transport("ws", live_model="gemini-live-1", live_audio=True), "ws")
            self.assertEqual(rt.live_transport, "ws")
            self.assertEqual(rt.config.live_ws_model, "gemini-live-1")
            self.assertTrue(rt.live_audio)
            self.assertIsNone(rt.live_adapter)

            rt.live_adapter = object()
            self.assertEqual(
                rt.set_live_transport("webrtc", live_model="gemini-live-duplex-1", live_audio=True),
                "webrtc",
            )
            self.assertEqual(rt.live_transport, "webrtc")
            self.assertEqual(rt.config.live_ws_model, "gemini-live-duplex-1")
            self.assertTrue(rt.live_audio)
            self.assertIsNone(rt.live_adapter)
        finally:
            rt.close()

        seq = iter(["ws", "webrtc", "local"])
        hud = FloatingHUD(
            on_submit=lambda _t: None,
            on_mic=lambda: None,
            on_pause_toggle=lambda: None,
            on_stop=lambda: None,
            withdraw=True,
            register_hotkey=False,
            live_transport="local",
            on_live_transport_cycle=lambda: next(seq),
        )
        try:
            self.assertEqual(hud.transport_btn.cget("text"), "Local")
            hud._handle_live_transport_cycle()
            self.assertEqual(hud.transport_btn.cget("text"), "Live WS")
            self.assertEqual(hud.cloud_live_label.cget("text"), CLOUD_LIVE_WS_BADGE)
            self.assertTrue(hud._cloud_privacy_shown)
            hud._handle_live_transport_cycle()
            self.assertEqual(hud.transport_btn.cget("text"), "Live Duplex")
            self.assertIn("Live Duplex", hud.subtitle.cget("text"))
            self.assertEqual(hud.cloud_live_label.cget("text"), CLOUD_LIVE_WEBRTC_BADGE)
            hud._handle_live_transport_cycle()
            self.assertEqual(hud.transport_btn.cget("text"), "Local")
            hud._apply_brain_mode_ui("antigravity")
            self.assertIn("Local / AGY", hud.subtitle.cget("text"))
            hud._handle_brain_mode_cycle()
            self.assertIn("Local / Hybrid", hud.subtitle.cget("text"))
        finally:
            hud.close()

        root = Path(__file__).resolve().parent.parent
        bat_files = sorted(p.name for p in root.glob("*.bat"))
        self.assertEqual(bat_files, ["start_agy_cloud.bat"])
        content = (root / "start_agy_cloud.bat").read_text(encoding="utf-8")
        self.assertNotIn("set gemini_api_key=", content.lower())
        self.assertNotIn('set "gemini_api_key=', content.lower())
        self.assertNotIn("AIza", content)
        self.assertNotIn("AQ.", content)

    def test_voice_on_status_callback(self) -> None:
        from skydive_agy.local_voice import FasterWhisperVoiceEngine

        statuses: list[str] = []
        eng = FasterWhisperVoiceEngine(
            model_size="base",
            on_status=statuses.append,
        )
        with patch.object(eng, "_deps_available", return_value=(True, "")):
            with patch.object(eng, "_load_model", return_value=object()):
                with patch.object(eng, "_record_utterance", side_effect=lambda **kw: (eng._listen_stop.set(), __import__("numpy").empty(0, dtype=__import__("numpy").float32))[1]):
                    started = eng.start_continuous_listen(on_transcript=lambda _t: None)
                    self.assertTrue(started)
                    if eng._listen_thread is not None:
                        eng._listen_thread.join(timeout=2.0)
        self.assertTrue(any("Loading offline voice" in s for s in statuses), statuses)
        self.assertTrue(any("ready" in s for s in statuses), statuses)

    def test_direct_cloud_launchers_disable_local_vlm(self) -> None:
        from pathlib import Path

        root = Path(__file__).resolve().parent.parent
        cloud = (root / "start_agy_cloud.bat").read_text(encoding="utf-8")
        self.assertIn("--brain antigravity", cloud)
        self.assertIn("--no-local-caption", cloud)
        self.assertIn("--agy-vision-fallback", cloud)
        self.assertIn("--voice-to-agy", cloud)
        self.assertIn("--agy-executor-model gemini-helium-low", cloud)
        self.assertIn("--fast-reflexes", cloud)
        self.assertNotIn("set gemini_api_key=", cloud.lower())
        self.assertNotIn('set "gemini_api_key=', cloud.lower())
        self.assertNotIn("AIza", cloud)
        self.assertNotIn("AQ.", cloud)


if __name__ == "__main__":
    unittest.main()
