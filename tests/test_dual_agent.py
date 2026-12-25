import tempfile
import time
import unittest
from pathlib import Path

from PIL import Image

from skydive_agy.adapters.base import AdapterHealth, ModelAdapter
from skydive_agy.config import AssistantConfig
from skydive_agy.controller import DesktopAssistantController
from skydive_agy.dual_agent import DualAgentRuntime
from skydive_agy.input_win32 import Win32InputController
from skydive_agy.models import AssistantStep, DesktopAction
from skydive_agy.screen import ScreenFrame, ScreenObserver
from skydive_agy.voice import NullVoiceEngine


class _RecordingAdapter(ModelAdapter):
    name = "recording"

    def __init__(self) -> None:
        self.received_frames: list[Path] = []
        self.requests: list[str] = []
        self.is_running = False
        self.started = False
        self.closed = False

    def start(self, frames_dir: Path | None = None) -> None:
        self.started = True
        self.is_running = True

    def close(self) -> None:
        self.closed = True
        self.is_running = False

    def health_check(self) -> AdapterHealth:
        return AdapterHealth(self.name, True, True, False, "ok")

    def plan_step(self, user_request: str, frame: ScreenFrame, history: list[str]) -> AssistantStep:
        self.requests.append(user_request)
        self.received_frames.append(frame.path)
        return AssistantStep(
            spoken_response="Done.",
            status_summary="Done",
            actions=(DesktopAction(type="highlight", x=40, y=50, label="Seen"),),
            done=True,
        )


class TestDualAgent(unittest.TestCase):
    def _build_runtime(self, tmp_path: Path):
        cfg = AssistantConfig(
            project_root=tmp_path,
            dry_run=True,
            voice_backend="none",
            purge_frames_on_exit=True,
        )
        grab_count = [0]

        def fake_grab() -> Image.Image:
            grab_count[0] += 1
            return Image.new("RGB", (320, 180), color=(grab_count[0] % 250, 20, 40))

        obs = ScreenObserver(cfg.frames_dir, max_frames_kept=3, grab_fn=fake_grab)
        act = Win32InputController(dry_run=True, default_glide_sec=0.0)
        adapter = _RecordingAdapter()
        voice = NullVoiceEngine()
        ctrl = DesktopAssistantController(
            config=cfg,
            adapter=adapter,
            observer=obs,
            actuator=act,
            voice=voice,
        )
        rt = DualAgentRuntime(controller=ctrl, observer_fps=5.0, min_diff_ratio=0.0)
        return rt, adapter, act, ctrl, cfg

    def test_observer_precaptures_hot_frame_and_executor_reuses_it(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rt, adapter, _act, _ctrl, cfg = self._build_runtime(Path(tmp))
            rt.start(enable_voice_stream=False, prewarm_adapter=True)
            try:
                self.assertTrue(adapter.started)
                # Wait briefly for ObserverAgent to capture at least one hot frame.
                deadline = time.time() + 2.0
                while rt.observer_agent.latest_frame is None and time.time() < deadline:
                    time.sleep(0.05)
                hot = rt.observer_agent.latest_frame
                self.assertIsNotNone(hot)

                kind = rt.submit("highlight the center")
                self.assertEqual(kind, "queued_task")

                deadline = time.time() + 2.0
                while rt.status().completed_tasks < 1 and time.time() < deadline:
                    time.sleep(0.05)

                self.assertEqual(adapter.requests, ["highlight the center"])
                self.assertEqual(adapter.received_frames[0], hot.path)  # type: ignore[union-attr]
                self.assertIsNotNone(rt.status().last_latency_sec)
            finally:
                rt.stop(purge_frames=True)
            self.assertTrue(adapter.closed)
            self.assertEqual(list(cfg.frames_dir.glob("frame_*.png")), [])

    def test_quick_type_bypasses_llm_and_executes_directly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rt, adapter, act, _ctrl, _cfg = self._build_runtime(Path(tmp))
            rt.start(enable_voice_stream=False, prewarm_adapter=False)
            try:
                kind = rt.submit("quick type hello from voice")
                self.assertEqual(kind, "direct_action")
                deadline = time.time() + 2.0
                while rt.status().completed_tasks < 1 and time.time() < deadline:
                    time.sleep(0.05)
                self.assertEqual(adapter.requests, [])
                self.assertIn("type_text('hello from voice')", "\n".join(act.history))
            finally:
                rt.stop(purge_frames=True)

    def test_voice_barge_in_stop_pause_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rt, _adapter, _act, ctrl, _cfg = self._build_runtime(Path(tmp))
            self.assertEqual(rt.observer_agent.handle_spoken_text("pause"), "paused")
            self.assertTrue(ctrl.control.paused)
            self.assertEqual(rt.observer_agent.handle_spoken_text("resume"), "resumed")
            self.assertFalse(ctrl.control.paused)
            self.assertEqual(rt.observer_agent.handle_spoken_text("stop"), "stopped")
            self.assertTrue(ctrl.control.stopped)

    def test_parse_args_supports_dual_agent_flag(self) -> None:
        from run_assistant import parse_args

        args = parse_args(["--dual-agent", "--profile", "fastest", "--observer-fps", "2.0"])
        self.assertTrue(args.dual_agent)
        self.assertEqual(args.profile, "fastest")
        self.assertEqual(args.observer_fps, 2.0)

    def test_instant_reflex_router_and_fastest_effort_none(self) -> None:
        from skydive_agy.dual_agent import parse_instant_command

        self.assertEqual(parse_instant_command("type Hello World").type, "type_text")  # type: ignore[union-attr]
        self.assertEqual(parse_instant_command("write My name is Subham").text, "My name is Subham")  # type: ignore[union-attr]
        self.assertEqual(parse_instant_command("open word").app_name, "new word")  # type: ignore[union-attr]
        self.assertEqual(parse_instant_command("scroll down").scroll_delta, -360)  # type: ignore[union-attr]
        self.assertEqual(parse_instant_command("undo").keys, ("ctrl", "z"))  # type: ignore[union-attr]
        self.assertEqual(parse_instant_command("press enter").keys, ("enter",))  # type: ignore[union-attr]
        self.assertIsNone(parse_instant_command("highlight the center button on screen"))

        cfg = AssistantConfig()
        cfg.apply_profile("fastest")
        self.assertIsNone(cfg.effort)
        self.assertEqual(cfg.orchestrator_model, "gemini-helium-medium")

    def test_steering_revision_cancels_stale_action_batch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = AssistantConfig(project_root=tmp_path, dry_run=True, voice_backend="none")
            obs = ScreenObserver(
                cfg.frames_dir,
                max_frames_kept=2,
                grab_fn=lambda: Image.new("RGB", (320, 180), color=(10, 20, 30)),
            )
            act = Win32InputController(dry_run=True, default_glide_sec=0.0)
            ctrl = DesktopAssistantController(
                config=cfg,
                adapter=_RecordingAdapter(),
                observer=obs,
                actuator=act,
                voice=NullVoiceEngine(),
            )
            rev = ctrl.control.bump_revision()
            frame = obs.capture()
            self.assertEqual(frame.frame_id, 1)
            self.assertGreater(frame.capture_ms, 0)
            # Simulate a newer steering command arriving before the step runs.
            ctrl.control.bump_revision()
            hist = ctrl.run_request("stale command", initial_frame=frame, expected_revision=rev)
            self.assertIn("steering revision", "\n".join(hist))
            self.assertEqual(act.history, [])

    def test_windows_speech_continuous_listener_uses_explicit_recognizer(self) -> None:
        from skydive_agy.voice import WindowsSpeechFallbackEngine

        eng = WindowsSpeechFallbackEngine()
        errs: list[str] = []
        ok = eng.start_continuous_listen(lambda _t: None, lambda e: errs.append(e))
        self.assertTrue(ok)
        time.sleep(0.8)
        eng.stop_continuous_listen()
        self.assertEqual(errs, [])


if __name__ == "__main__":
    unittest.main()
