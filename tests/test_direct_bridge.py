"""Offline unit tests for skydive_agy.direct_bridge and desk_cli.py."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from skydive_agy.audit import RedactedAuditLog
from skydive_agy.direct_bridge import cleanup_frames, execute_actions, parse_action_list
from skydive_agy.input_win32 import Win32InputController


class TestDirectBridge(unittest.TestCase):
    def test_parse_action_list_formats_and_shorthand(self) -> None:
        single = parse_action_list('{"action":"open_app","app":"calc.exe"}')
        self.assertEqual(len(single), 1)
        self.assertEqual(single[0].type, "open_app")
        self.assertEqual(single[0].app_name, "calc.exe")

        many = parse_action_list(
            [
                {"action": "wait", "seconds": 0.25},
                {"type": "click", "x": 10, "y": 20},
            ]
        )
        self.assertEqual(many[0].type, "wait")
        self.assertEqual(many[0].duration_ms, 250)
        self.assertEqual(many[1].type, "click")
        self.assertEqual((many[1].x, many[1].y), (10, 20))

        wrapped = parse_action_list({"actions": [{"type": "done"}]})
        self.assertEqual(len(wrapped), 1)
        self.assertEqual(wrapped[0].type, "done")

    def test_parse_action_list_rejects_unsupported_type(self) -> None:
        with self.assertRaises(ValueError):
            parse_action_list('{"type":"shell_exec","text":"whoami"}')

    def test_execute_actions_scales_and_offsets_coordinates(self) -> None:
        actuator = Win32InputController(dry_run=True, use_virtual_screen=True)
        actions = parse_action_list(
            [
                {"type": "click", "x": 100, "y": 50},
                {"type": "drag", "x": 10, "y": 20, "end_x": 30, "end_y": 40},
                {"type": "highlight", "box": [1, 2, 3, 4]},
            ]
        )
        res = execute_actions(
            actions,
            origin_x=1920,
            origin_y=0,
            scale_x=2.0,
            scale_y=2.0,
            dry_run=True,
            actuator=actuator,
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["executed"][0], "click(2120,100)")
        self.assertEqual(res["executed"][1], "drag(1940,40->1980,80)")
        self.assertEqual(res["executed"][2], "highlight(1922,4,1926,8)")

    def test_execute_actions_blocks_high_risk_before_any_step(self) -> None:
        actuator = Win32InputController(dry_run=True)
        actions = parse_action_list(
            [
                {"type": "click", "x": 10, "y": 10},
                {"type": "open_app", "app_name": "powershell.exe"},
            ]
        )
        res = execute_actions(actions, dry_run=True, actuator=actuator)
        self.assertFalse(res["ok"])
        self.assertTrue(res["blocked_high_risk"])
        self.assertEqual(res["action_type"], "open_app")
        self.assertEqual(res["executed"], [])
        self.assertEqual(actuator.history, [])

        alt_f4 = parse_action_list([{"type": "press_keys", "keys": ["alt", "f4"]}])
        res_key = execute_actions(alt_f4, dry_run=True, actuator=actuator)
        self.assertFalse(res_key["ok"])
        self.assertTrue(res_key["blocked_high_risk"])
        self.assertEqual(actuator.history, [])

        allowed = execute_actions(
            actions,
            dry_run=True,
            confirm_high_risk=True,
            actuator=actuator,
        )
        self.assertTrue(allowed["ok"])
        self.assertEqual(len(allowed["executed"]), 2)

    def test_execute_actions_redacts_secrets_in_audit_log(self) -> None:
        audit = RedactedAuditLog()
        secret = "sk-1234567890abcdefghijklmnop"
        actions = parse_action_list([{"type": "type_text", "text": f"token={secret}"}])
        res = execute_actions(actions, dry_run=True, audit=audit)
        self.assertTrue(res["ok"])
        self.assertNotIn(secret, res["executed"][0])
        self.assertNotIn(secret, res["actuator_history"][0])
        self.assertNotIn(secret, audit.snapshot()[0].detail)
        self.assertIn("<REDACTED>", audit.snapshot()[0].detail)

    def test_cleanup_frames_removes_only_frame_pngs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "frame_123_direct.png").write_bytes(b"png")
            (root / "keep_me.txt").write_text("ok", encoding="utf-8")
            removed = cleanup_frames(root)
            self.assertEqual(removed, 1)
            self.assertFalse((root / "frame_123_direct.png").exists())
            self.assertTrue((root / "keep_me.txt").exists())

    def test_desk_cli_reflex_and_act_dry_run(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        proc_ref = subprocess.run(
            [sys.executable, "desk_cli.py", "--no-daemon", "reflex", "--dry-run", "open calc"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        self.assertEqual(proc_ref.returncode, 0, proc_ref.stderr)
        data_ref = json.loads(proc_ref.stdout)
        self.assertTrue(data_ref["ok"])
        self.assertTrue(data_ref["matched"])
        self.assertEqual(data_ref["executed"], ["open_app(calculator)"])

        proc_act = subprocess.run(
            [
                sys.executable,
                "desk_cli.py",
                "--no-daemon",
                "act",
                "--dry-run",
                "--json",
                '[{"action":"click","x":12,"y":34},{"action":"wait","seconds":0.05}]',
            ],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        self.assertEqual(proc_act.returncode, 0, proc_act.stderr)
        data_act = json.loads(proc_act.stdout)
        self.assertTrue(data_act["ok"])
        self.assertEqual(data_act["executed"], ["click(12,34)", "wait(50ms)"])


if __name__ == "__main__":
    unittest.main()
