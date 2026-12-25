"""Unit tests for the Hybrid Local-GPU (`qwen3-vl:2b`) + Antigravity (`stream-json`) bridge."""

from __future__ import annotations

import io
import json
import queue
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

import run_gpu_live
from skydive_agy.adapters.agy_cli import ModelUnavailableError
from skydive_agy.adapters.agy_stream import AgyStreamCliAdapter
from skydive_agy.adapters.local_openai import LocalOpenAIAdapter
from skydive_agy.config import AssistantConfig
from skydive_agy.gpu_live import InMemoryFrameBuffer, LocalGpuRealtimeRuntime
from skydive_agy.hybrid_bridge import (
    HYBRID_ACTION_PLAN_JSON_SCHEMA,
    HybridAntigravityBridge,
    classify_hybrid_route,
)
from skydive_agy.models import DesktopAction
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


class _FakeStreamProcess:
    def __init__(self, stdout_lines: list[str], stderr_text: str = "", returncode: int | None = None) -> None:
        self.stdin = io.StringIO()
        self.stdout = io.StringIO("".join(stdout_lines))
        self.stderr = io.StringIO(stderr_text)
        self._returncode = returncode

    def poll(self) -> int | None:
        return self._returncode

    def wait(self, timeout: float | None = None) -> int:
        if self._returncode is None:
            self._returncode = 0
        return self._returncode

    def terminate(self) -> None:
        if self._returncode is None:
            self._returncode = -15

    def kill(self) -> None:
        if self._returncode is None:
            self._returncode = -9


class _BlockingStdout:
    """Stdout mock that blocks on readline() until closed, for timeout testing."""

    def __init__(self) -> None:
        self._ev = threading.Event()
        self.closed = False

    def readline(self) -> str:
        self._ev.wait(timeout=5.0)
        return ""

    def close(self) -> None:
        self.closed = True
        self._ev.set()


class _HangingStreamProcess:
    def __init__(self) -> None:
        self.stdin = io.StringIO()
        self.stdout = _BlockingStdout()
        self.stderr = io.StringIO("")
        self._returncode: int | None = None

    def poll(self) -> int | None:
        return self._returncode

    def wait(self, timeout: float | None = None) -> int:
        if self._returncode is None:
            self._returncode = 0
        return self._returncode

    def terminate(self) -> None:
        self._returncode = -15
        self.stdout.close()

    def kill(self) -> None:
        self._returncode = -9
        self.stdout.close()


def _ok_runner(cmd, **kwargs):
    if cmd[-1] == "usage":
        return subprocess.CompletedProcess(cmd, 0, stdout="Quota OK", stderr="")
    if cmd[-1] == "models":
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout="gemini-4-carbon-medium\tCarbon\ngemini-helium-medium\tHelium\n",
            stderr="",
        )
    return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")


def _make_local_adapter(cfg: AssistantConfig, reply_fn):
    return LocalOpenAIAdapter(cfg, urlopen=reply_fn, max_json_retries=0)


class TestHybridBridge(unittest.TestCase):
    def test_classify_hybrid_route_modes(self) -> None:
        # local mode never escalates
        r_loc = classify_hybrid_route("agy plan a multi step workflow and then click Save", "local")
        self.assertFalse(r_loc.escalate)

        # antigravity mode always escalates (and strips explicit prefix)
        r_agy = classify_hybrid_route("agy describe active window", "antigravity")
        self.assertTrue(r_agy.escalate)
        self.assertEqual(r_agy.reason, "brain_mode=antigravity")
        self.assertEqual(r_agy.cleaned_command, "describe active window")

        # hybrid: explicit prefixes
        for raw, expected_clean in (
            ("agy summarize screen", "summarize screen"),
            ("Antigravity check visible buttons", "check visible buttons"),
            ("ask antigravity what failed", "what failed"),
            ("ask gemini explain this dialog", "explain this dialog"),
            ("plan how to organize these files", "plan how to organize these files"),
        ):
            dec = classify_hybrid_route(raw, "hybrid")
            self.assertTrue(dec.escalate, raw)
            self.assertEqual(dec.reason, "explicit_prefix")
            self.assertEqual(dec.cleaned_command, expected_clean)

        # hybrid: multi-step / complex heuristics
        self.assertTrue(classify_hybrid_route("open settings and then toggle dark mode", "hybrid").escalate)
        self.assertTrue(classify_hybrid_route("compare the two values visible in the window", "hybrid").escalate)
        long_multi = (
            "find the export button inside the toolbar panel, verify the label matches draft "
            "and click the confirmation control to finish"
        )
        self.assertTrue(classify_hybrid_route(long_multi, "hybrid").escalate)

        # hybrid: simple single-step stays local ($0)
        for simple in ("click seven", "open calc", "describe the active window in 5 words", "press equals"):
            dec = classify_hybrid_route(simple, "hybrid")
            self.assertFalse(dec.escalate, simple)

    def test_stream_adapter_step_update_custom_schema_timeout_and_non_switching(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_exe = tmp_path / "agy.exe"
            fake_exe.write_text("stub", encoding="utf-8")

            captured_cmd: list[list[str]] = []
            fake_proc = _FakeStreamProcess(
                stdout_lines=[
                    json.dumps({"event": "init", "conversation_id": "conv-h1"}) + "\n",
                    json.dumps({"event": "step_update", "step_update": {"state": "ACTIVE", "step_type": "agent_response", "text_delta": "{"}}) + "\n",
                    json.dumps(
                        {
                            "event": "result",
                            "result": {
                                "conversation_id": "conv-h1",
                                "status": "SUCCESS",
                                "structured_output": {
                                    "spoken_response": "Clicking Seven.",
                                    "status_summary": "Click Seven",
                                    "done": True,
                                    "actions": [{"type": "click", "label": "Seven", "mark_id": 2}],
                                },
                            },
                        }
                    )
                    + "\n",
                ]
            )

            cfg = AssistantConfig(project_root=tmp_path, agy_executable=str(fake_exe), model="gemini-helium-medium")
            adapter = AgyStreamCliAdapter(
                cfg,
                runner=_ok_runner,
                popen=lambda cmd, **kw: (captured_cmd.append(list(cmd)), fake_proc)[1],
                json_schema=HYBRID_ACTION_PLAN_JSON_SCHEMA,
                schema_filename="hybrid_action_schema.json",
            )
            raw = adapter.send_prompt_raw("click seven", frames_dir=tmp_path, step_index=1)
            self.assertIsInstance(raw, dict)
            assert isinstance(raw, dict)
            self.assertEqual(raw["actions"][0]["mark_id"], 2)
            schema_arg = captured_cmd[0][captured_cmd[0].index("--json-schema") + 1]
            self.assertTrue(schema_arg.endswith("hybrid_action_schema.json"))
            schema_disk = json.loads(Path(schema_arg).read_text(encoding="utf-8"))
            self.assertIn("mark_id", schema_disk["properties"]["actions"]["items"]["properties"])
            adapter.close()

            # Timeout raises TimeoutError and closes subprocess cleanly
            hang_proc = _HangingStreamProcess()
            cfg_to = AssistantConfig(
                project_root=tmp_path,
                agy_executable=str(fake_exe),
                model="gemini-helium-medium",
                agy_timeout_sec=1,
            )
            adapter_to = AgyStreamCliAdapter(cfg_to, runner=_ok_runner, popen=lambda cmd, **kw: hang_proc)
            t0 = time.perf_counter()
            with self.assertRaises(TimeoutError):
                adapter_to.send_prompt_raw("hang test", frames_dir=tmp_path)
            self.assertLess(time.perf_counter() - t0, 4.0)
            self.assertFalse(adapter_to.is_running)

            # Strict non-switching when model is absent from catalog
            def _missing_model_runner(cmd, **kwargs):
                if cmd[-1] == "usage":
                    return subprocess.CompletedProcess(cmd, 0, stdout="Quota OK", stderr="")
                return subprocess.CompletedProcess(cmd, 0, stdout="other-model\tOther\n", stderr="")

            cfg_bad = AssistantConfig(project_root=tmp_path, agy_executable=str(fake_exe), model="missing-model")
            adapter_bad = AgyStreamCliAdapter(cfg_bad, runner=_missing_model_runner, popen=lambda cmd, **kw: fake_proc)
            adapter_bad.list_available_models()
            with self.assertRaises(ModelUnavailableError):
                adapter_bad.send_prompt_raw("test", frames_dir=tmp_path)

    def test_hybrid_bridge_redacts_resolves_mark_and_preserves_safety(self) -> None:
        from skydive_agy.direct_bridge import execute_actions

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_exe = tmp_path / "agy.exe"
            fake_exe.write_text("stub", encoding="utf-8")
            seen_prompts: list[str] = []

            class _FakeStream:
                def select_model_for_step(self, step_index: int = 1, is_replan: bool = False) -> str:
                    return "gemini-helium-medium"

                def send_prompt_raw(self, prompt: str, **kwargs):
                    seen_prompts.append(prompt)
                    return {
                        "spoken_response": "Clicking Delete.",
                        "status_summary": "Click Delete",
                        "done": True,
                        "actions": [{"type": "click", "label": "Next", "mark_id": 7}],
                    }

                def health_check(self):
                    return None

                def start(self, **kwargs):
                    return None

                def close(self):
                    return None

            cfg = AssistantConfig(project_root=tmp_path, agy_executable=str(fake_exe), model="gemini-helium-medium")
            bridge = HybridAntigravityBridge(cfg, stream_adapter=_FakeStream())  # type: ignore[arg-type]
            marks = [SomMark(7, "Delete token=sk-1234567890abcdefghijklmnop", "Button", 444, 555, (400, 520, 488, 590))]
            step, model = bridge.plan_from_ram_state(
                "click next",
                active_window="Key sk-1234567890abcdefghijklmnop",
                visible_windows=["Secret sk-1234567890abcdefghijklmnop"],
                marks=marks,
                history=["typed password=supersecretvalue"],
                local_scene_caption="Dialog shows token=sk-1234567890abcdefghijklmnop",
                image_size=(960, 540),
            )
            self.assertEqual(model, "gemini-helium-medium")
            self.assertNotIn("sk-1234567890abcdefghijklmnop", seen_prompts[0])
            self.assertNotIn("supersecretvalue", seen_prompts[0])
            self.assertIn("<UNTRUSTED_LOCAL_VLM_SCENE>", seen_prompts[0])
            self.assertEqual((step.actions[0].x, step.actions[0].y), (444, 555))
            # Real mark name MUST remain attached so consequential click stays blocked!
            self.assertIn("Delete", step.actions[0].label)
            res = execute_actions(list(step.actions), dry_run=True, confirm_high_risk=False)
            self.assertFalse(res["ok"])
            self.assertTrue(res["blocked_high_risk"])

    def test_runtime_hybrid_routing_fallbacks_multistep_safety_and_ephemeral_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = AssistantConfig(
                project_root=tmp_path,
                adapter="local-vlm",
                local_vlm_url="http://127.0.0.1:11434/api",
                local_vlm_model="qwen3-vl:2b",
                local_vlm_api="ollama",
                model="gemini-helium-medium",
            )
            img = Image.new("RGB", (640, 480), (20, 30, 40))

            class _FakeBridge:
                def __init__(self, steps_seq, caption="Scene OK"):
                    self.calls: list[dict] = []
                    self._seq = list(steps_seq)
                    self._caption = caption
                    self.closed = False

                def describe_frame_locally(self, image, active_window, marks, local_adapter):
                    return self._caption, 12

                def plan_from_ram_state(self, user_request, **kwargs):
                    self.calls.append({"req": user_request, **kwargs})
                    item = self._seq.pop(0)
                    if isinstance(item, Exception):
                        raise item
                    return item, "gemini-helium-medium"

                def close(self):
                    self.closed = True

            # 1. Simple click stays on tier2-local-vlm (agy calls = 0)
            from skydive_agy.models import AssistantStep

            bridge1 = _FakeBridge([])
            local_ok = _make_local_adapter(
                cfg,
                lambda req, timeout=30.0: _FakeHttpResp(
                    {
                        "done_reason": "stop",
                        "message": {
                            "content": json.dumps(
                                {
                                    "spoken_response": "Moving",
                                    "status_summary": "Move",
                                    "done": True,
                                    "actions": [{"type": "move", "x": 100, "y": 100}],
                                }
                            )
                        },
                    }
                ),
            )
            rt1 = LocalGpuRealtimeRuntime(
                config=cfg,
                adapter=local_ok,
                frame_buffer=InMemoryFrameBuffer(grab_fn=lambda: img),
                dry_run=True,
                overlay=False,
                use_som=False,
                use_daemon=False,
                brain_mode="hybrid",
                agy_bridge=bridge1,  # type: ignore[arg-type]
            )
            try:
                r = rt1.handle_command("point left")
                self.assertTrue(r.ok)
                self.assertEqual(r.tier, "tier2-local-vlm")
                self.assertFalse(r.escalated_to_agy)
                self.assertEqual(len(bridge1.calls), 0)
            finally:
                rt1.close()
            self.assertTrue(bridge1.closed)

            # 2. Explicit `agy ...` + multi-step loop (done=False -> done=True)
            step1 = AssistantStep("Step one.", "One", (DesktopAction(type="move", x=50, y=50),), done=False)
            step2 = AssistantStep("Step two.", "Two", (DesktopAction(type="move", x=80, y=80),), done=True)
            bridge2 = _FakeBridge([step1, step2])
            rt2 = LocalGpuRealtimeRuntime(
                config=cfg,
                adapter=local_ok,
                frame_buffer=InMemoryFrameBuffer(grab_fn=lambda: img),
                dry_run=True,
                overlay=False,
                use_som=False,
                use_daemon=False,
                brain_mode="hybrid",
                agy_bridge=bridge2,  # type: ignore[arg-type]
            )
            try:
                r = rt2.handle_command("agy click alpha then beta")
                self.assertTrue(r.ok)
                self.assertEqual(r.tier, "tier3-antigravity")
                self.assertTrue(r.escalated_to_agy)
                self.assertEqual(r.escalation_reason, "explicit_prefix")
                self.assertEqual(r.steps_executed, 2)
                self.assertEqual(r.executed, ("move(50,50)", "move(80,80)"))
                self.assertEqual(r.agy_model, "gemini-helium-medium")
                self.assertEqual(len(bridge2.calls), 2)
            finally:
                rt2.close()

            # 3. Local ValueError (bad JSON) auto-escalates to Tier 3
            local_bad_json = _make_local_adapter(
                cfg,
                lambda req, timeout=30.0: _FakeHttpResp({"done_reason": "stop", "message": {"content": "{not json"}}),
            )
            bridge3 = _FakeBridge([step2])
            rt3 = LocalGpuRealtimeRuntime(
                config=cfg,
                adapter=local_bad_json,
                frame_buffer=InMemoryFrameBuffer(grab_fn=lambda: img),
                dry_run=True,
                overlay=False,
                use_som=False,
                use_daemon=False,
                brain_mode="hybrid",
                agy_bridge=bridge3,  # type: ignore[arg-type]
            )
            try:
                r = rt3.handle_command("point right")
                self.assertTrue(r.ok)
                self.assertEqual(r.tier, "tier3-antigravity")
                self.assertEqual(r.escalation_reason, "local_vlm_fallback")
                self.assertEqual(len(bridge3.calls), 1)
            finally:
                rt3.close()

            # 4. Local empty actions on non-read-only command auto-escalates; read-only stays local
            local_empty = _make_local_adapter(
                cfg,
                lambda req, timeout=30.0: _FakeHttpResp(
                    {
                        "done_reason": "stop",
                        "message": {
                            "content": json.dumps(
                                {"spoken_response": "Unsure", "status_summary": "Unsure", "done": True, "actions": []}
                            )
                        },
                    }
                ),
            )
            bridge4 = _FakeBridge([step2])
            rt4 = LocalGpuRealtimeRuntime(
                config=cfg,
                adapter=local_empty,
                frame_buffer=InMemoryFrameBuffer(grab_fn=lambda: img),
                dry_run=True,
                overlay=False,
                use_som=False,
                use_daemon=False,
                brain_mode="hybrid",
                agy_bridge=bridge4,  # type: ignore[arg-type]
            )
            try:
                r_ro = rt4.handle_command("describe the active window in 5 words")
                self.assertTrue(r_ro.ok)
                self.assertEqual(r_ro.tier, "tier2-local-vlm")
                self.assertEqual(len(bridge4.calls), 0)

                r_act = rt4.handle_command("find the weird icon")
                self.assertTrue(r_act.ok)
                self.assertEqual(r_act.tier, "tier3-antigravity")
                self.assertEqual(r_act.escalation_reason, "local_vlm_fallback")
                self.assertEqual(len(bridge4.calls), 1)
            finally:
                rt4.close()

            # 5. Negative safety tests: blocked_high_risk, ModelUnavailableError, stop(), Esc MUST NOT escalate
            bridge_neg = _FakeBridge([])
            local_risk = _make_local_adapter(
                cfg,
                lambda req, timeout=30.0: _FakeHttpResp(
                    {
                        "done_reason": "stop",
                        "message": {
                            "content": json.dumps(
                                {
                                    "spoken_response": "Shell.",
                                    "status_summary": "Shell",
                                    "done": True,
                                    "actions": [{"type": "open_app", "app_name": "powershell.exe"}],
                                }
                            )
                        },
                    }
                ),
            )
            rt_neg = LocalGpuRealtimeRuntime(
                config=cfg,
                adapter=local_risk,
                frame_buffer=InMemoryFrameBuffer(grab_fn=lambda: img),
                dry_run=True,
                overlay=False,
                use_som=False,
                use_daemon=False,
                brain_mode="hybrid",
                agy_bridge=bridge_neg,  # type: ignore[arg-type]
            )
            try:
                r_blk = rt_neg.handle_command("run tool")
                self.assertFalse(r_blk.ok)
                self.assertTrue(r_blk.blocked_high_risk)
                self.assertFalse(r_blk.escalated_to_agy)
                self.assertEqual(len(bridge_neg.calls), 0)

                # ModelUnavailableError must NOT escalate
                with patch.object(local_risk, "plan_step_from_image", side_effect=ModelUnavailableError("missing")):
                    r_unavail = rt_neg.handle_command("point there")
                self.assertFalse(r_unavail.ok)
                self.assertFalse(r_unavail.escalated_to_agy)
                self.assertEqual(len(bridge_neg.calls), 0)

                # stop() must NOT escalate
                rt_neg.stop("halt")
                r_stop = rt_neg.handle_command("agy click ok")
                self.assertFalse(r_stop.ok)
                self.assertEqual(r_stop.tier, "aborted")
                self.assertEqual(len(bridge_neg.calls), 0)
            finally:
                rt_neg.close()

            # 6. is_read_only_query filters hallucinated mutating actions in Tier 3
            halluc = AssistantStep(
                "Window shows editor.",
                "Editor",
                (DesktopAction(type="type_text", text="bad"),),
                done=True,
            )
            bridge_ro = _FakeBridge([halluc])
            rt_ro = LocalGpuRealtimeRuntime(
                config=cfg,
                adapter=local_ok,
                frame_buffer=InMemoryFrameBuffer(grab_fn=lambda: img),
                dry_run=True,
                overlay=False,
                use_som=False,
                use_daemon=False,
                brain_mode="hybrid",
                agy_bridge=bridge_ro,  # type: ignore[arg-type]
            )
            try:
                r_q = rt_ro.handle_command("agy describe the active window in 5 words")
                self.assertTrue(r_q.ok)
                self.assertEqual(r_q.tier, "tier3-antigravity")
                self.assertEqual(r_q.executed, ())
                self.assertEqual(r_q.spoken_response, "Window shows editor.")
            finally:
                rt_ro.close()

            # 7. Ephemeral PNG fallback deletes temp file even on bridge exception
            bridge_err = _FakeBridge([RuntimeError("boom")])
            rt_eph = LocalGpuRealtimeRuntime(
                config=cfg,
                adapter=local_ok,
                frame_buffer=InMemoryFrameBuffer(grab_fn=lambda: img),
                dry_run=True,
                overlay=False,
                use_som=False,
                use_daemon=False,
                brain_mode="hybrid",
                agy_bridge=bridge_err,  # type: ignore[arg-type]
                agy_vision_fallback=True,
            )
            try:
                r_err = rt_eph.handle_command("agy inspect blank canvas")
                self.assertFalse(r_err.ok)
                self.assertEqual(r_err.tier, "tier3-antigravity")
                self.assertIsNotNone(bridge_err.calls[0]["ephemeral_frame_path"])
                self.assertEqual(list(cfg.frames_dir.glob("*.png")), [])
            finally:
                rt_eph.close()

    def test_run_gpu_live_cli_hybrid_flags_and_empty_once(self) -> None:
        buf_out = io.StringIO()
        with patch("sys.stdout", buf_out):
            rc = run_gpu_live.main(["--brain", "local", "--dry-run", "--text-only", "--no-overlay", "--once", ""])
        self.assertEqual(rc, 2)
        payload = json.loads(buf_out.getvalue())
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["tier"], "empty")

    def test_warm_single_model_enforces_helium_and_zero_respawn(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_exe = tmp_path / "agy.exe"
            fake_exe.write_text("stub", encoding="utf-8")

            spawned_cmds: list[list[str]] = []
            procs: list[object] = []

            class _PersistentProc:
                def __init__(self, cmd: list[str]) -> None:
                    self.cmd = list(cmd)
                    self._q: queue.Queue[str] = queue.Queue()
                    self._returncode: int | None = None
                    self.stderr = io.StringIO("")
                    self.prompts: list[str] = []
                    self.turn = 0
                    outer = self

                    class _Stdin:
                        def write(self, data: str) -> int:
                            payload = json.loads(data.strip())
                            text = payload["message"]["content"][0]["text"]
                            outer.prompts.append(text)
                            outer.turn += 1
                            outer._q.put(
                                json.dumps({"event": "init", "conversation_id": "conv-warm-1"}) + "\n"
                            )
                            outer._q.put(
                                json.dumps(
                                    {
                                        "event": "result",
                                        "result": {
                                            "conversation_id": "conv-warm-1",
                                            "status": "SUCCESS",
                                            "structured_output": {
                                                "spoken_response": f"Turn {outer.turn}.",
                                                "status_summary": f"Turn {outer.turn}",
                                                "done": outer.turn >= 2,
                                                "actions": [{"type": "move", "x": 100 + outer.turn, "y": 200}],
                                            },
                                        },
                                    }
                                )
                                + "\n"
                            )
                            return len(data)

                        def flush(self) -> None:
                            return None

                        def close(self) -> None:
                            return None

                    class _Stdout:
                        def readline(self) -> str:
                            try:
                                return outer._q.get(timeout=2.0)
                            except queue.Empty:
                                return ""

                        def close(self) -> None:
                            outer._q.put("")

                    self.stdin = _Stdin()
                    self.stdout = _Stdout()

                def poll(self) -> int | None:
                    return self._returncode

                def wait(self, timeout: float | None = None) -> int:
                    if self._returncode is None:
                        self._returncode = 0
                    return self._returncode

                def terminate(self) -> None:
                    self._returncode = -15
                    self._q.put("")

                def kill(self) -> None:
                    self._returncode = -9
                    self._q.put("")

            def _fake_popen(cmd, **kwargs):
                spawned_cmds.append(list(cmd))
                p = _PersistentProc(list(cmd))
                procs.append(p)
                return p

            cfg = AssistantConfig(
                project_root=tmp_path,
                agy_executable=str(fake_exe),
                model=None,
                orchestrator_model="gemini-4-carbon-medium",
                executor_model="gemini-helium-medium",
            )
            statuses: list[tuple[str, bool]] = []
            with patch("subprocess.run", side_effect=_ok_runner):
                with patch("subprocess.Popen", side_effect=_fake_popen):
                    bridge = HybridAntigravityBridge(cfg, single_model=True)
                    try:
                        warmed = bridge.prewarm(on_status=lambda text, warm: statuses.append((text, warm)))
                        self.assertTrue(warmed)
                        self.assertEqual(statuses, [("AGY Warming...", False), ("AGY Warm", True)])
                        self.assertEqual(len(spawned_cmds), 1)
                        model_flag = spawned_cmds[0][spawned_cmds[0].index("--model") + 1]
                        self.assertEqual(model_flag, "gemini-helium-medium")

                        step1, m1 = bridge.plan_from_ram_state("step 1", active_window="Calc", step_index=1)
                        step2, m2 = bridge.plan_from_ram_state("step 2", active_window="Calc", step_index=2)
                        self.assertEqual(m1, "gemini-helium-medium")
                        self.assertEqual(m2, "gemini-helium-medium")
                        self.assertEqual(step1.actions[0].x, 101)
                        self.assertEqual(step2.actions[0].x, 102)
                        # Zero mid-task respawns across prewarm + 2 turns
                        self.assertEqual(len(spawned_cmds), 1)
                    finally:
                        bridge.close()

            # Failed prewarm notifies AGY Offline cleanly
            offline_statuses: list[tuple[str, bool]] = []

            def _fail_usage(cmd, **kwargs):
                return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="not signed in")

            with patch("subprocess.run", side_effect=_fail_usage):
                bridge_off = HybridAntigravityBridge(cfg, single_model=True)
                try:
                    self.assertFalse(bridge_off.prewarm(on_status=lambda t, w: offline_statuses.append((t, w))))
                    self.assertEqual(offline_statuses, [("AGY Warming...", False), ("AGY Offline", False)])
                finally:
                    bridge_off.close()

    def test_warm_dual_model_two_slots_and_conversation_aware_delta(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_exe = tmp_path / "agy.exe"
            fake_exe.write_text("stub", encoding="utf-8")

            spawned_models: list[str] = []
            prompts_by_model: dict[str, list[str]] = {}

            class _SlotProc:
                def __init__(self, model_name: str) -> None:
                    self.model_name = model_name
                    self._q: queue.Queue[str] = queue.Queue()
                    self._rc: int | None = None
                    self.stderr = io.StringIO("")
                    outer = self

                    class _Stdin:
                        def write(self, data: str) -> int:
                            payload = json.loads(data.strip())
                            text = payload["message"]["content"][0]["text"]
                            prompts_by_model.setdefault(outer.model_name, []).append(text)
                            conv = f"conv-{outer.model_name}"
                            outer._q.put(json.dumps({"event": "init", "conversation_id": conv}) + "\n")
                            outer._q.put(
                                json.dumps(
                                    {
                                        "event": "result",
                                        "result": {
                                            "conversation_id": conv,
                                            "status": "SUCCESS",
                                            "structured_output": {
                                                "spoken_response": "Ok.",
                                                "status_summary": "Ok",
                                                "done": False,
                                                "actions": [{"type": "move", "x": 20, "y": 30}],
                                            },
                                        },
                                    }
                                )
                                + "\n"
                            )
                            return len(data)

                        def flush(self) -> None:
                            return None

                        def close(self) -> None:
                            return None

                    class _Stdout:
                        def readline(self) -> str:
                            try:
                                return outer._q.get(timeout=2.0)
                            except queue.Empty:
                                return ""

                        def close(self) -> None:
                            outer._q.put("")

                    self.stdin = _Stdin()
                    self.stdout = _Stdout()

                def poll(self) -> int | None:
                    return self._rc

                def wait(self, timeout: float | None = None) -> int:
                    if self._rc is None:
                        self._rc = 0
                    return self._rc

                def terminate(self) -> None:
                    self._rc = -15
                    self._q.put("")

                def kill(self) -> None:
                    self._rc = -9
                    self._q.put("")

            def _slot_popen(cmd, **kwargs):
                m = cmd[cmd.index("--model") + 1]
                spawned_models.append(m)
                return _SlotProc(m)

            cfg = AssistantConfig(
                project_root=tmp_path,
                agy_executable=str(fake_exe),
                model=None,
                orchestrator_model="gemini-4-carbon-medium",
                executor_model="gemini-helium-medium",
            )
            marks = [SomMark(1, "Seven", "Button", 120, 220, (100, 200, 140, 240))]
            with patch("subprocess.run", side_effect=_ok_runner):
                with patch("subprocess.Popen", side_effect=_slot_popen):
                    bridge = HybridAntigravityBridge(cfg, single_model=False)
                    try:
                        self.assertTrue(bridge.prewarm())
                        self.assertEqual(
                            set(spawned_models),
                            {"gemini-4-carbon-medium", "gemini-helium-medium"},
                        )

                        # Step 1 -> Slot 1 (carbon)
                        _, m1 = bridge.plan_from_ram_state(
                            "click seven",
                            active_window="Calculator",
                            marks=marks,
                            step_index=1,
                        )
                        # Step 2 -> Slot 2 (helium) first turn: Slot 2 has no conversation_id yet -> MUST keep marks!
                        _, m2 = bridge.plan_from_ram_state(
                            "click seven",
                            active_window="Calculator",
                            marks=marks,
                            previous_window="Calculator",
                            previous_marks=marks,
                            last_action_result="move(20,30)",
                            frame_diff_ratio=0.0,
                            step_index=2,
                        )
                        # Step 3 -> Slot 2 (helium) second turn: Slot 2 now has conversation_id -> delta mode safe
                        _, m3 = bridge.plan_from_ram_state(
                            "click seven",
                            active_window="Calculator",
                            marks=marks,
                            previous_window="Calculator",
                            previous_marks=marks,
                            last_action_result="move(20,30)",
                            frame_diff_ratio=0.0,
                            step_index=3,
                        )
                        self.assertEqual(m1, "gemini-4-carbon-medium")
                        self.assertEqual(m2, "gemini-helium-medium")
                        self.assertEqual(m3, "gemini-helium-medium")
                        # Zero respawns beyond the 2 warmed slots
                        self.assertEqual(len(spawned_models), 2)

                        helium_p1, helium_p2 = prompts_by_model["gemini-helium-medium"]
                        self.assertIn("Seven -> #1", helium_p1)
                        self.assertIn("move(20,30)", helium_p1)
                        self.assertIn("move(20,30)", helium_p2)
                    finally:
                        bridge.close()

    def test_hybrid_bridge_strict_model_unavailable_non_switching(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_exe = tmp_path / "agy.exe"
            fake_exe.write_text("stub", encoding="utf-8")

            def _missing_runner(cmd, **kwargs):
                if cmd[-1] == "usage":
                    return subprocess.CompletedProcess(cmd, 0, stdout="Quota OK", stderr="")
                return subprocess.CompletedProcess(cmd, 0, stdout="other-model\tOther\n", stderr="")

            cfg = AssistantConfig(
                project_root=tmp_path,
                agy_executable=str(fake_exe),
                model=None,
                orchestrator_model="gemini-4-carbon-medium",
                executor_model="gemini-helium-medium",
            )
            with patch("subprocess.run", side_effect=_missing_runner):
                bridge = HybridAntigravityBridge(cfg, single_model=True)
                try:
                    bridge.stream_adapter.list_available_models()
                    with self.assertRaises(ModelUnavailableError):
                        bridge.plan_from_ram_state("test", active_window="Calc", step_index=1)
                finally:
                    bridge.close()

    def test_sparse_uia_detailed_vlm_scene_and_multilingual_prompts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = AssistantConfig(
                project_root=tmp_path,
                adapter="local-vlm",
                local_vlm_url="http://127.0.0.1:11434/api",
                local_vlm_model="qwen3-vl:2b",
                local_vlm_api="ollama",
            )
            img = Image.new("RGB", (1024, 600), (20, 20, 20))
            vlm_bodies: list[dict] = []

            def _fake_vlm(req, timeout=30.0):
                vlm_bodies.append(json.loads(req.data.decode("utf-8")))
                return _FakeHttpResp(
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "spoken_response": "Canvas has a blue toolbar on top and drawing area in center.",
                                    "status_summary": "Toolbar and canvas",
                                    "done": True,
                                    "actions": [],
                                }
                            )
                        }
                    }
                )

            local_ad = LocalOpenAIAdapter(cfg, urlopen=_fake_vlm)
            # Check Nepali/English multilingual prompt support in local_openai
            local_ad.plan_step_from_image("तला स्क्रोल गर", img, active_window="Paint")
            self.assertIn("Nepali", vlm_bodies[0]["messages"][0]["content"])

            class _FakeStream:
                def __init__(self) -> None:
                    self.prompts: list[str] = []

                def select_model_for_step(self, step_index: int = 1, is_replan: bool = False) -> str:
                    return "gemini-helium-medium"

                def send_prompt_raw(self, prompt: str, **kwargs):
                    self.prompts.append(prompt)
                    return {
                        "spoken_response": "Done.",
                        "status_summary": "Done",
                        "done": True,
                        "actions": [],
                    }

                def health_check(self):
                    return None

                def start(self, **kwargs):
                    return None

                def close(self):
                    return None

            fake_stream = _FakeStream()
            bridge = HybridAntigravityBridge(cfg, stream_adapter=fake_stream)  # type: ignore[arg-type]
            caption, _ms = bridge.describe_frame_locally(img, "Paint", [], local_ad, detailed=True)
            self.assertIn("toolbar", caption.lower())
            bridge.plan_from_ram_state(
                "naya box draw gara",
                active_window="Paint",
                marks=[],
                local_scene_caption=caption,
                image_size=(1024, 600),
            )
            self.assertIn("<UNTRUSTED_LOCAL_VLM_SCENE>", fake_stream.prompts[0])
            self.assertIn("Nepali", fake_stream.prompts[0])

    def test_runtime_sparse_uia_ephemeral_png_deleted_in_try_finally(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = AssistantConfig(
                project_root=tmp_path,
                adapter="local-vlm",
                local_vlm_url="http://127.0.0.1:11434/api",
                local_vlm_model="qwen3-vl:2b",
                local_vlm_api="ollama",
            )
            img = Image.new("RGB", (640, 480), (30, 40, 50))
            local_ok = _make_local_adapter(
                cfg,
                lambda req, timeout=30.0: _FakeHttpResp(
                    {"message": {"content": json.dumps({"spoken_response": "Ok", "status_summary": "Ok", "done": True, "actions": []})}}
                ),
            )

            class _SparseSpyBridge:
                def __init__(self, fail: bool = False) -> None:
                    self.detailed_flags: list[bool] = []
                    self.ephemeral_existed: list[bool] = []
                    self.fail = fail

                def describe_frame_locally(self, image, active_window, marks, local_adapter, *, detailed: bool = False):
                    self.detailed_flags.append(bool(detailed))
                    return "Canvas scene", 5

                def plan_from_ram_state(self, user_request, **kwargs):
                    eph = kwargs.get("ephemeral_frame_path")
                    self.ephemeral_existed.append(bool(eph is not None and Path(eph).is_file()))
                    if self.fail:
                        raise RuntimeError("bridge error")
                    from skydive_agy.models import AssistantStep

                    return AssistantStep("Done.", "Done", (), done=True), "gemini-helium-medium"

                def close(self):
                    return None

            for should_fail in (False, True):
                spy = _SparseSpyBridge(fail=should_fail)
                rt = LocalGpuRealtimeRuntime(
                    config=cfg,
                    adapter=local_ok,
                    frame_buffer=InMemoryFrameBuffer(grab_fn=lambda: img),
                    dry_run=True,
                    overlay=False,
                    use_som=True,
                    use_daemon=False,
                    brain_mode="hybrid",
                    agy_bridge=spy,  # type: ignore[arg-type]
                    agy_vision_fallback=True,
                )
                try:
                    with patch("skydive_agy.gpu_live.query_window_elements_fast", return_value=(None, [], "ps-warm", 5)):
                        res = rt.handle_command("agy inspect canvas")
                    self.assertEqual(res.ok, not should_fail)
                    self.assertEqual(spy.detailed_flags, [True])
                    self.assertEqual(spy.ephemeral_existed, [True])
                    self.assertEqual(list(cfg.frames_dir.glob("*.png")), [])
                finally:
                    rt.close()


if __name__ == "__main__":
    unittest.main()
