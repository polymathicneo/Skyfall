import asyncio
import json
import unittest
from unittest.mock import patch

from PIL import Image

from skydive_agy.adapters.gemini_live_ws import (
    GeminiLiveWebSocketAdapter,
    build_setup_message,
    encode_jpeg_frame_message,
    encode_tool_response_message,
    parse_live_server_event,
    run_live_session,
)
from skydive_agy.config import AssistantConfig
from skydive_agy.input_win32 import Win32InputController
from skydive_agy.live_session import LiveDictationRouter
from skydive_agy.safety import ExecutionControl


class _FakeWebSocket:
    def __init__(self, incoming: list[str]) -> None:
        self._incoming = list(incoming)
        self.sent: list[dict] = []

    async def send(self, payload: str) -> None:
        self.sent.append(json.loads(payload))

    async def recv(self) -> str:
        return self._incoming.pop(0)


class TestGeminiLiveWebSocket(unittest.TestCase):
    def test_health_check_without_api_key_reports_honest_limitation(self) -> None:
        with patch.dict("os.environ", {"GEMINI_API_KEY": ""}, clear=False):
            adapter = GeminiLiveWebSocketAdapter(AssistantConfig(), api_key="")
            health = adapter.health_check()
            self.assertFalse(health.ready)
            self.assertFalse(health.uses_existing_agy_quota)
            self.assertIn("GEMINI_API_KEY", health.details)

    def test_protocol_encoders_and_parser(self) -> None:
        setup = build_setup_message("models/gemini-2.0-flash-live-001")
        self.assertEqual(setup["setup"]["model"], "models/gemini-2.0-flash-live-001")
        self.assertTrue(setup["setup"]["tools"][0]["functionDeclarations"])

        img = Image.new("RGB", (1600, 900), color=(30, 80, 160))
        frame_msg = encode_jpeg_frame_message(img, max_width=640, quality=70)
        chunk = frame_msg["realtimeInput"]["mediaChunks"][0]
        self.assertEqual(chunk["mimeType"], "image/jpeg")
        self.assertTrue(len(chunk["data"]) > 50)

        resp = encode_tool_response_message("c1", "desktop_action", {"ok": True})
        self.assertEqual(resp["toolResponse"]["functionResponses"][0]["id"], "c1")

        ev = parse_live_server_event(
            json.dumps(
                {
                    "toolCall": {
                        "functionCalls": [
                            {
                                "id": "call-42",
                                "name": "desktop_action",
                                "args": {"type": "click", "x": 120, "y": 240, "label": "OK"},
                            }
                        ]
                    },
                    "serverContent": {
                        "modelTurn": {"parts": [{"text": "Clicking OK."}]},
                        "turnComplete": True,
                    },
                }
            )
        )
        self.assertEqual(ev.text_deltas, ("Clicking OK.",))
        self.assertTrue(ev.turn_complete)
        self.assertEqual(ev.tool_calls[0].action.type, "click")
        self.assertEqual((ev.tool_calls[0].action.x, ev.tool_calls[0].action.y), (120, 240))

    def test_run_live_session_executes_tool_call_and_replies(self) -> None:
        incoming = [
            json.dumps({"setupComplete": {}}),
            json.dumps(
                {
                    "toolCall": {
                        "functionCalls": [
                            {
                                "id": "tc-1",
                                "name": "desktop_action",
                                "args": {"type": "click", "x": 50, "y": 60, "label": "Target"},
                            }
                        ]
                    }
                }
            ),
            json.dumps(
                {
                    "serverContent": {
                        "modelTurn": {"parts": [{"text": "Done clicking."}]},
                        "turnComplete": True,
                    }
                }
            ),
        ]
        ws = _FakeWebSocket(incoming)
        executed: list[str] = []
        spoken: list[str] = []

        def _exec(action):
            executed.append(f"{action.type}({action.x},{action.y})")
            return True, "clicked"

        img = Image.new("RGB", (320, 180), color=(0, 0, 0))
        result = asyncio.run(
            run_live_session(
                ws=ws,
                user_prompt="Click target",
                initial_image=img,
                execute_action=_exec,
                on_text=spoken.append,
            )
        )
        self.assertEqual(executed, ["click(50,60)"])
        self.assertEqual(spoken, ["Done clicking."])
        self.assertEqual(result, ["Done clicking."])
        # setup + jpeg frame + clientContent + toolResponse
        self.assertEqual(len(ws.sent), 4)
        self.assertIn("setup", ws.sent[0])
        self.assertIn("realtimeInput", ws.sent[1])
        self.assertIn("clientContent", ws.sent[2])
        self.assertIn("toolResponse", ws.sent[3])

    def test_live_dictation_router_types_and_handles_voice_commands(self) -> None:
        act = Win32InputController(dry_run=True, default_glide_sec=0.0)
        ctrl = ExecutionControl()
        stopped = []
        router = LiveDictationRouter(
            actuator=act,
            control=ctrl,
            on_stop_requested=lambda: stopped.append(True),
        )
        router.active = True
        self.assertEqual(router.handle_transcript("My name is Subham"), "typed")
        self.assertEqual(router.handle_transcript("new line"), "command")
        self.assertEqual(router.handle_transcript("backspace"), "command")
        self.assertEqual(router.handle_transcript("stop dictating"), "stopped")
        self.assertFalse(router.active)
        self.assertEqual(stopped, [True])
        joined = "\n".join(act.history)
        self.assertIn("type_text('My name is Subham ')", joined)
        self.assertIn("press_keys(['enter'])", joined)
        self.assertIn("press_keys(['backspace'])", joined)


if __name__ == "__main__":
    unittest.main()
