"""Mocked unit tests for the opt-in persistent NDJSON streaming CLI adapter."""

from __future__ import annotations

import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from skydive_agy.adapters.agy_cli import ModelUnavailableError
from skydive_agy.adapters.agy_stream import AgyStreamCliAdapter, encode_ndjson_user_message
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


class _FakeStreamProcess:
    """Minimal mock of `subprocess.Popen` for NDJSON stream-json testing."""

    def __init__(self, stdout_lines: list[str], stderr_text: str = "", returncode: int | None = None) -> None:
        self.stdin = io.StringIO()
        self.stdout = io.StringIO("".join(stdout_lines))
        self.stderr = io.StringIO(stderr_text)
        self._returncode = returncode
        self.terminated = False
        self.killed = False
        self.waited = False

    def poll(self) -> int | None:
        return self._returncode

    def wait(self, timeout: float | None = None) -> int:
        self.waited = True
        if self._returncode is None:
            self._returncode = 0
        return self._returncode

    def terminate(self) -> None:
        self.terminated = True
        if self._returncode is None:
            self._returncode = -15

    def kill(self) -> None:
        self.killed = True
        if self._returncode is None:
            self._returncode = -9


def _ok_runner(cmd, **kwargs):
    if cmd[-1] == "usage":
        return subprocess.CompletedProcess(cmd, 0, stdout="Quota OK", stderr="")
    if cmd[-1] == "models":
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout="gemini-4-carbon-medium\tCarbon Medium\ngemini-helium-medium\tHelium Medium\n",
            stderr="",
        )
    return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")


class TestAgyStreamCliAdapter(unittest.TestCase):
    def test_encode_ndjson_user_message_is_single_line_json(self) -> None:
        line = encode_ndjson_user_message("hello\nworld", conversation_id="conv-1")
        self.assertTrue(line.endswith("\n"))
        self.assertEqual(line.count("\n"), 1)
        data = json.loads(line)
        self.assertEqual(data["event"], "user")
        self.assertEqual(data["conversation_id"], "conv-1")
        self.assertEqual(data["message"]["content"][0]["text"], "hello\nworld")

    def test_start_uses_stream_json_flags_and_parses_ndjson_response(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_exe = tmp_path / "agy.exe"
            fake_exe.write_text("stub", encoding="utf-8")

            captured_cmds: list[list[str]] = []
            step_event = {
                "event": "result",
                "result": {
                    "conversation_id": "conv-stream-42",
                    "status": "SUCCESS",
                    "structured_output": {
                        "spoken_response": "Pointing to the button.",
                        "status_summary": "Highlight button",
                        "done": True,
                        "actions": [{"type": "highlight", "x": 120, "y": 240, "label": "OK"}],
                    },
                },
            }
            fake_proc = _FakeStreamProcess(
                stdout_lines=[
                    json.dumps({"event": "init", "conversation_id": "conv-stream-42"}) + "\n",
                    "\n",
                    json.dumps({"event": "progress", "status": "thinking"}) + "\n",
                    json.dumps(step_event) + "\n",
                ]
            )

            def fake_popen(cmd, **kwargs):
                captured_cmds.append(list(cmd))
                return fake_proc

            cfg = AssistantConfig(project_root=tmp_path, agy_executable=str(fake_exe))
            adapter = AgyStreamCliAdapter(cfg, runner=_ok_runner, popen=fake_popen)
            frame = _dummy_frame(tmp_path)

            step = adapter.plan_step("point at OK", frame, ["previous action"], step_index=1)
            self.assertEqual(step.spoken_response, "Pointing to the button.")
            self.assertTrue(step.done)
            self.assertEqual(step.actions[0].type, "highlight")
            self.assertEqual(adapter._conversation_id, "conv-stream-42")
            self.assertTrue(adapter.is_running)

            self.assertEqual(len(captured_cmds), 1)
            cmd = captured_cmds[0]
            self.assertNotIn("--print", cmd)
            self.assertIn("--input-format", cmd)
            self.assertIn("stream-json", cmd)
            self.assertIn("--output-format", cmd)
            self.assertIn("--json-schema", cmd)
            self.assertIn("--disable-slash-commands", cmd)
            self.assertIn("--add-dir", cmd)
            self.assertIn("--model", cmd)
            self.assertEqual(cmd[cmd.index("--model") + 1], "gemini-4-carbon-medium")
            self.assertNotIn("--dangerously-skip-permissions", cmd)

            adapter.close()
            self.assertFalse(adapter.is_running)
            self.assertTrue(fake_proc.stdin.closed)
            self.assertTrue(fake_proc.stdout.closed)
            self.assertTrue(fake_proc.stderr.closed)
            self.assertTrue(fake_proc.waited)

    def test_missing_model_in_catalog_raises_model_unavailable_without_switching(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_exe = tmp_path / "agy.exe"
            fake_exe.write_text("stub", encoding="utf-8")

            def catalog_missing_carbon(cmd, **kwargs):
                if cmd[-1] == "usage":
                    return subprocess.CompletedProcess(cmd, 0, stdout="Quota OK", stderr="")
                return subprocess.CompletedProcess(
                    cmd,
                    0,
                    stdout="other-model\tOther Model\n",
                    stderr="",
                )

            cfg = AssistantConfig(
                project_root=tmp_path,
                agy_executable=str(fake_exe),
                orchestrator_model="gemini-4-carbon-medium",
                executor_model="gemini-helium-medium",
            )
            adapter = AgyStreamCliAdapter(cfg, runner=catalog_missing_carbon, popen=_FakeStreamProcess)
            models = adapter.list_available_models()
            self.assertEqual(models, ("other-model",))

            with self.assertRaises(ModelUnavailableError):
                adapter.select_model_for_step(step_index=1)

            with self.assertRaises(ModelUnavailableError):
                adapter.plan_step("highlight center", _dummy_frame(tmp_path), [], step_index=1)

    def test_stream_error_event_for_unavailable_model_raises_and_closes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_exe = tmp_path / "agy.exe"
            fake_exe.write_text("stub", encoding="utf-8")

            fake_proc = _FakeStreamProcess(
                stdout_lines=[
                    json.dumps(
                        {
                            "type": "error",
                            "error": "Model 'gemini-helium-medium' is not available on this plan.",
                        }
                    )
                    + "\n"
                ]
            )

            cfg = AssistantConfig(project_root=tmp_path, agy_executable=str(fake_exe))
            adapter = AgyStreamCliAdapter(
                cfg,
                runner=_ok_runner,
                popen=lambda cmd, **kwargs: fake_proc,
            )

            with self.assertRaises(ModelUnavailableError):
                adapter.plan_step("next step", _dummy_frame(tmp_path), [], step_index=2)

            self.assertFalse(adapter.is_running)
            self.assertTrue(fake_proc.stdin.closed)
            self.assertTrue(fake_proc.stdout.closed)
            self.assertTrue(fake_proc.stderr.closed)

    def test_reset_conversation_clears_id_and_closes_process(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_exe = tmp_path / "agy.exe"
            fake_exe.write_text("stub", encoding="utf-8")

            fake_proc = _FakeStreamProcess(stdout_lines=[])
            cfg = AssistantConfig(project_root=tmp_path, agy_executable=str(fake_exe))
            adapter = AgyStreamCliAdapter(
                cfg,
                runner=_ok_runner,
                popen=lambda cmd, **kwargs: fake_proc,
            )
            adapter.start(frames_dir=tmp_path)
            adapter._conversation_id = "conv-old"
            self.assertTrue(adapter.is_running)

            adapter.reset_conversation()
            self.assertIsNone(adapter._conversation_id)
            self.assertFalse(adapter.is_running)
            self.assertTrue(fake_proc.stdin.closed)
            # Calling close() again is a safe no-op.
            adapter.close()


if __name__ == "__main__":
    unittest.main()
