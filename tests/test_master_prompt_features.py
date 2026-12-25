import subprocess
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from skydive_agy.adapters import AgyCliAdapter, ModelUnavailableError
from skydive_agy.adapters.base import AdapterHealth, ModelAdapter
from skydive_agy.audit import RedactedAuditLog
from skydive_agy.config import AssistantConfig
from skydive_agy.controller import DesktopAssistantController
from skydive_agy.input_win32 import Win32InputController
from skydive_agy.models import AssistantStep, DesktopAction, parse_assistant_step
from skydive_agy.safety import validate_target_window
from skydive_agy.screen import ScreenFrame, ScreenObserver
from skydive_agy.voice import NullVoiceEngine


class _FixedStepAdapter(ModelAdapter):
    name = "fixed"

    def __init__(self, step: AssistantStep, on_before_plan=None) -> None:
        self._step = step
        self._on_before_plan = on_before_plan

    def health_check(self) -> AdapterHealth:
        return AdapterHealth(self.name, True, True, False, "ok")

    def plan_step(self, user_request: str, frame: ScreenFrame, history: list[str]) -> AssistantStep:
        if self._on_before_plan:
            self._on_before_plan()
        return self._step


class TestMasterPromptFeatures(unittest.TestCase):
    def test_missing_model_in_catalog_raises_without_switching(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_exe = tmp_path / "agy.exe"
            fake_exe.write_text("stub", encoding="utf-8")

            def fake_runner(cmd, **kwargs):
                return subprocess.CompletedProcess(
                    cmd,
                    0,
                    stdout="gemini-4-neon-medium\tGemini Neon (Medium)\n",
                    stderr="",
                )

            cfg = AssistantConfig(project_root=tmp_path, agy_executable=str(fake_exe))
            adapter = AgyCliAdapter(cfg, runner=fake_runner)
            ok, msg = adapter.verify_requested_models_in_catalog()
            self.assertFalse(ok)
            self.assertIn("NOT silently switch", msg)
            with self.assertRaises(ModelUnavailableError):
                adapter.select_model_for_step(1)
            with self.assertRaises(ModelUnavailableError):
                adapter.select_model_for_step(2)

    def test_plan_step_runtime_model_error_does_not_retry_other_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_exe = tmp_path / "agy.exe"
            fake_exe.write_text("stub", encoding="utf-8")
            calls: list[list[str]] = []

            def fake_runner(cmd, **kwargs):
                calls.append(cmd)
                if cmd[-1] == "usage":
                    return subprocess.CompletedProcess(cmd, 0, stdout="Quota OK", stderr="")
                return subprocess.CompletedProcess(
                    cmd, 1, stdout="", stderr="Error: model not available on your plan"
                )

            frame = ScreenFrame(
                path=tmp_path / "shot.png",
                width=640,
                height=360,
                timestamp=0.0,
                active_window_title="Test",
                visible_windows=("Test",),
                changed_ratio=0.5,
            )
            cfg = AssistantConfig(project_root=tmp_path, agy_executable=str(fake_exe))
            adapter = AgyCliAdapter(cfg, runner=fake_runner)
            with self.assertRaises(ModelUnavailableError):
                adapter.plan_step("hi", frame, [], step_index=1)
            print_calls = [c for c in calls if "--print" in c]
            self.assertEqual(len(print_calls), 1)
            self.assertIn("gemini-4-carbon-medium", print_calls[0])

    def test_move_middle_click_and_target_window_parse_and_dry_run(self) -> None:
        step = parse_assistant_step(
            {
                "spoken_response": "Moving and middle clicking.",
                "status_summary": "Move + middle click",
                "done": True,
                "actions": [
                    {"type": "move", "x": 100, "y": 150, "target_window": "Notepad"},
                    {"type": "middle_click", "x": 120, "y": 160, "target_window": "Notepad"},
                ],
            }
        )
        self.assertEqual(step.actions[0].type, "move")
        self.assertEqual(step.actions[1].type, "middle_click")
        self.assertEqual(step.actions[0].target_window, "Notepad")

        act = Win32InputController(dry_run=True)
        act.move_cursor(100, 150)
        act.middle_click(120, 160)
        self.assertIn("middle_click(120, 160)", "\n".join(act.history))

    def test_validate_target_window_rejects_drift_and_mismatch(self) -> None:
        act_type = DesktopAction(type="type_text", text="hello")
        drift = validate_target_window(act_type, "Untitled - Notepad", "Bank Login - Chrome")
        self.assertFalse(drift.valid)
        ok_same = validate_target_window(act_type, "Untitled - Notepad", "Untitled - Notepad")
        self.assertTrue(ok_same.valid)

        act_click = DesktopAction(type="click", x=10, y=10, target_window="Notepad")
        mismatch = validate_target_window(act_click, "Notepad", "Calculator")
        self.assertFalse(mismatch.valid)

    def test_inter_action_mouse_override_stops_and_shows_paused_cursor(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = AssistantConfig(project_root=tmp_path, dry_run=True, voice_backend="none")
            obs = ScreenObserver(
                cfg.frames_dir,
                max_frames_kept=2,
                grab_fn=lambda: Image.new("RGB", (640, 360), color=(0, 0, 0)),
            )
            act = Win32InputController(dry_run=True)
            paused_calls: list[tuple[int, int, str]] = []
            step = AssistantStep(
                spoken_response="Two moves.",
                status_summary="Two moves",
                done=True,
                actions=(
                    DesktopAction(type="move", x=100, y=100, label="First"),
                    DesktopAction(type="move", x=200, y=200, label="Second"),
                ),
            )
            ctrl = DesktopAssistantController(
                config=cfg,
                adapter=_FixedStepAdapter(step),
                observer=obs,
                actuator=act,
                voice=NullVoiceEngine(),
                on_paused_cursor=lambda x, y, l: paused_calls.append((x, y, l)),
            )
            # Simulate user physically moving mouse far away after first move.
            orig_move = act.move_cursor

            def move_then_user_bumps(x, y, **kwargs):
                res = orig_move(x, y, **kwargs)
                if (x, y) == (100, 100):
                    act._virtual_pos = (400, 400)
                return res

            act.move_cursor = move_then_user_bumps  # type: ignore[method-assign]
            history = ctrl.run_request("move twice")
            self.assertEqual(len(paused_calls), 1)
            self.assertIn("Physical mouse movement", "\n".join(history))

    def test_redacted_audit_log_scrubs_and_bounds(self) -> None:
        audit = RedactedAuditLog(max_entries=2)
        audit.record("a", "password=topSecret123")
        audit.record("b", "second")
        audit.record("c", "third")
        snap = audit.snapshot()
        self.assertEqual(len(snap), 2)
        self.assertEqual(snap[0].kind, "b")
        self.assertEqual(snap[1].kind, "c")

        audit2 = RedactedAuditLog(max_entries=5)
        evt = audit2.record("input", "password=topSecret123 Bearer abcdef1234567890")
        self.assertNotIn("topSecret123", evt.detail)
        self.assertNotIn("abcdef1234567890", evt.detail)
        self.assertIn("<REDACTED>", evt.detail)

    def test_turbo_auto_proceeds_medium_but_still_confirms_high_risk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = AssistantConfig(project_root=tmp_path, dry_run=True, turbo=True, voice_backend="none")
            obs = ScreenObserver(
                cfg.frames_dir,
                max_frames_kept=2,
                grab_fn=lambda: Image.new("RGB", (640, 360), color=(0, 0, 0)),
            )
            act = Win32InputController(dry_run=True, default_glide_sec=0.0)
            prompts: list[str] = []
            step = AssistantStep(
                spoken_response="Testing turbo risk gates.",
                status_summary="Turbo gate",
                done=True,
                actions=(
                    DesktopAction(type="click", x=20, y=20, label="Submit form"),
                    DesktopAction(type="open_app", app_name="powershell.exe", label="Open shell"),
                ),
            )
            ctrl = DesktopAssistantController(
                config=cfg,
                adapter=_FixedStepAdapter(step),
                observer=obs,
                actuator=act,
                voice=NullVoiceEngine(),
                confirm_fn=lambda s, _r: (prompts.append(s), False)[1],
            )
            history = ctrl.run_request("run turbo test")
            self.assertEqual(prompts, ["Open shell"])
            self.assertIn("Executed click (Submit form)", history)
            self.assertIn("Denied by user: Open shell", "\n".join(history))
            self.assertTrue(any(e.kind == "turbo_auto_proceed" for e in ctrl.audit_log.snapshot()))

    def test_build_adapter_selects_stream_json(self) -> None:
        from run_assistant import build_adapter
        from skydive_agy.adapters import AgyStreamCliAdapter

        cfg = AssistantConfig(adapter="agy", transport="stream-json")
        adapter = build_adapter(cfg)
        self.assertIsInstance(adapter, AgyStreamCliAdapter)

    def test_apply_profile_switches_explicitly(self) -> None:
        cfg = AssistantConfig()
        label_fast = cfg.apply_profile("fastest")
        self.assertEqual(label_fast, "Fastest (Helium)")
        self.assertEqual(cfg.orchestrator_model, "gemini-helium-medium")
        self.assertEqual(cfg.executor_model, "gemini-helium-medium")
        self.assertTrue(cfg.turbo)
        self.assertEqual(cfg.action_delay_sec, 0.03)
        self.assertEqual(cfg.cursor_glide_sec, 0.04)

        label_nh = cfg.apply_profile("neon-helium")
        self.assertEqual(label_nh, "Neon+Helium")
        self.assertEqual(cfg.orchestrator_model, "gemini-4-neon-medium")
        self.assertEqual(cfg.executor_model, "gemini-helium-medium")
        self.assertFalse(cfg.turbo)

    def test_intra_step_open_app_refreshes_expected_window(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = AssistantConfig(project_root=tmp_path, dry_run=True, voice_backend="none")
            obs = ScreenObserver(
                cfg.frames_dir,
                max_frames_kept=2,
                grab_fn=lambda: Image.new("RGB", (640, 360), color=(0, 0, 0)),
            )
            act = Win32InputController(dry_run=True, default_glide_sec=0.0)
            active_win = ["PowerShell"]

            orig_open = act.open_app

            def open_and_focus(app_name: str) -> None:
                orig_open(app_name)
                active_win[0] = "Untitled - Notepad"

            act.open_app = open_and_focus  # type: ignore[method-assign]
            step = AssistantStep(
                spoken_response="Opening Notepad and typing.",
                status_summary="Open + type",
                done=True,
                actions=(
                    DesktopAction(type="open_app", app_name="notepad"),
                    DesktopAction(type="type_text", text="My name is Subham"),
                ),
            )
            ctrl = DesktopAssistantController(
                config=cfg,
                adapter=_FixedStepAdapter(step),
                observer=obs,
                actuator=act,
                voice=NullVoiceEngine(),
                active_window_fn=lambda: active_win[0],
            )
            history = ctrl.run_request("write in notepad")
            self.assertIn("Executed open_app", "\n".join(history))
            self.assertIn("Executed type_text", "\n".join(history))
            self.assertIn("type_text('My name is Subham')", "\n".join(act.history))


if __name__ == "__main__":
    unittest.main()
