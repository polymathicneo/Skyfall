import tempfile
import unittest
from pathlib import Path

from PIL import Image

from skydive_agy.adapters import ScriptedDemoAdapter
from skydive_agy.config import AssistantConfig
from skydive_agy.controller import DesktopAssistantController
from skydive_agy.input_win32 import Win32InputController
from skydive_agy.screen import ScreenObserver
from skydive_agy.voice import NullVoiceEngine


class TestController(unittest.TestCase):
    def _make_controller(self, tmp_path: Path, confirm_result: bool):
        cfg = AssistantConfig(project_root=tmp_path, adapter="demo", dry_run=True, voice_backend="none")
        observer = ScreenObserver(
            cfg.frames_dir,
            max_frames_kept=3,
            grab_fn=lambda: Image.new("RGB", (640, 360), color=(20, 20, 20)),
        )
        actuator = Win32InputController(dry_run=True)
        voice = NullVoiceEngine()
        notices: list[tuple[str, bool]] = []
        pointers: list[tuple[int, int, str]] = []
        boxes: list[tuple[tuple[int, int, int, int], str, bool]] = []
        confirm_calls: list[tuple[str, str]] = []

        ctrl = DesktopAssistantController(
            config=cfg,
            adapter=ScriptedDemoAdapter(),
            observer=observer,
            actuator=actuator,
            voice=voice,
            on_notice=lambda m, r: notices.append((m, r)),
            on_pointer=lambda x, y, l: pointers.append((x, y, l)),
            on_box=lambda b, l, r: boxes.append((b, l, r)),
            confirm_fn=lambda s, r: (confirm_calls.append((s, r)), confirm_result)[1],
        )
        return ctrl, actuator, voice, notices, pointers, boxes, confirm_calls

    def test_highlight_flow_runs_and_speaks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ctrl, _act, voice, notices, _ptrs, boxes, confirms = self._make_controller(Path(tmp), False)
            history = ctrl.run_request("highlight center")
            self.assertIn("Executed highlight", "\n".join(history))
            self.assertTrue(boxes)
            self.assertTrue(voice.spoken_history)
            self.assertTrue(notices)
            self.assertEqual(confirms, [])

    def test_consequential_action_denied_blocks_execution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ctrl, act, _voice, _notices, _ptrs, _boxes, confirms = self._make_controller(Path(tmp), False)
            history = ctrl.run_request("delete test")
            self.assertEqual(len(confirms), 1)
            self.assertIn("Denied by user", "\n".join(history))
            self.assertEqual(act.history, [])

    def test_consequential_action_allowed_executes_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ctrl, act, _voice, _notices, _ptrs, _boxes, confirms = self._make_controller(Path(tmp), True)
            history = ctrl.run_request("delete test")
            self.assertEqual(len(confirms), 1)
            self.assertIn("Executed press_keys", "\n".join(history))
            self.assertIn("press_keys(['delete'])", "\n".join(act.history))


if __name__ == "__main__":
    unittest.main()
