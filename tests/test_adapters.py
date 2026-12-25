import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from skydive_agy.adapters import AgyCliAdapter, AntigravitySdkAdapter, ScriptedDemoAdapter
from skydive_agy.config import AssistantConfig
from skydive_agy.screen import ScreenFrame


def _dummy_frame(tmp_path: Path) -> ScreenFrame:
    p = tmp_path / "shot.png"
    p.write_bytes(b"PNG")
    return ScreenFrame(
        path=p,
        width=1280,
        height=720,
        timestamp=0.0,
        active_window_title="Test Window",
        visible_windows=("Test Window",),
        changed_ratio=0.5,
    )


class TestAdapters(unittest.TestCase):
    def test_sdk_stub_reports_honest_limitation(self) -> None:
        stub = AntigravitySdkAdapter()
        health = stub.health_check()
        self.assertFalse(health.ready)
        self.assertFalse(health.uses_existing_agy_quota)
        with self.assertRaises(RuntimeError):
            with tempfile.TemporaryDirectory() as tmp:
                stub.plan_step("hi", _dummy_frame(Path(tmp)), [])

    def test_demo_adapter_handles_highlight_and_delete(self) -> None:
        demo = ScriptedDemoAdapter()
        with tempfile.TemporaryDirectory() as tmp:
            frame = _dummy_frame(Path(tmp))
            s1 = demo.plan_step("highlight center", frame, [])
            self.assertEqual(s1.actions[0].type, "highlight")
            s2 = demo.plan_step("delete test item", frame, [])
            self.assertTrue(any(a.requires_confirmation for a in s2.actions))

    def test_agy_cli_preflight_detects_unauthenticated_without_hanging(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_exe = tmp_path / "agy.exe"
            fake_exe.write_text("stub", encoding="utf-8")

            def fake_runner(cmd, **kwargs):
                self.assertEqual(cmd, [str(fake_exe), "usage"])
                return subprocess.CompletedProcess(
                    cmd,
                    1,
                    stdout="",
                    stderr="Error: Please sign in to view account usage.",
                )

            cfg = AssistantConfig(project_root=tmp_path, agy_executable=str(fake_exe))
            adapter = AgyCliAdapter(cfg, runner=fake_runner)
            health = adapter.health_check()
            self.assertFalse(health.ready)
            self.assertFalse(health.authenticated)
            self.assertTrue(health.uses_existing_agy_quota)

    def test_agy_cli_parses_structured_json_response(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_exe = tmp_path / "agy.exe"
            fake_exe.write_text("stub", encoding="utf-8")

            def fake_runner(cmd, **kwargs):
                if cmd[-1] == "usage":
                    return subprocess.CompletedProcess(cmd, 0, stdout="Quota OK", stderr="")
                envelope = {
                    "conversation_id": "conv-123",
                    "structured_output": {
                        "spoken_response": "Highlighting target.",
                        "status_summary": "Highlight target",
                        "done": True,
                        "actions": [{"type": "highlight", "x": 400, "y": 300, "label": "Target"}],
                    },
                }
                return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(envelope), stderr="")

            cfg = AssistantConfig(project_root=tmp_path, agy_executable=str(fake_exe))
            adapter = AgyCliAdapter(cfg, runner=fake_runner)
            step = adapter.plan_step("point at target", _dummy_frame(tmp_path), [])
            self.assertEqual(step.spoken_response, "Highlighting target.")
            self.assertTrue(step.done)
            self.assertEqual(adapter._conversation_id, "conv-123")


if __name__ == "__main__":
    unittest.main()
