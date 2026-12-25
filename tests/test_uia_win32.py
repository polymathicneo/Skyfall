"""Offline unit tests for skydive_agy.uia_win32."""

from __future__ import annotations

import json
import subprocess
import unittest
from unittest.mock import patch

from skydive_agy.direct_bridge import WindowMatch
from skydive_agy.uia_win32 import (
    UIElementInfo,
    parse_uia_json,
    pick_best_element,
    query_window_elements,
)


class TestUiaWin32(unittest.TestCase):
    def test_parse_uia_json_array_and_single_object(self) -> None:
        single = json.dumps(
            {
                "name": "Seven",
                "control_type": "Button",
                "x": 191,
                "y": 629,
                "left": 10,
                "top": 580,
                "width": 362,
                "height": 98,
                "automation_id": "num7Button",
            }
        )
        parsed = parse_uia_json(single)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0].name, "Seven")
        self.assertEqual((parsed[0].x, parsed[0].y), (191, 629))
        self.assertEqual(parse_uia_json("[]"), [])

    def test_pick_best_element_prefers_exact_then_prefix_then_substring(self) -> None:
        elems = [
            UIElementInfo("Clear all memory", "Button", 10, 10, 0, 0, 20, 20),
            UIElementInfo("Clear entry", "Button", 30, 10, 20, 0, 20, 20),
            UIElementInfo("Clear", "Button", 50, 10, 40, 0, 20, 20),
        ]
        self.assertEqual(pick_best_element(elems, "clear").name, "Clear")
        self.assertEqual(pick_best_element(elems, "clear e").name, "Clear entry")
        self.assertEqual(pick_best_element(elems, "memory").name, "Clear all memory")
        self.assertIsNone(pick_best_element(elems, "nonexistent"))

    def test_query_window_elements_mocked_runner(self) -> None:
        fake_win = WindowMatch(1234, "Calculator", 0, 0, 400, 600, 400, 600)
        fake_stdout = json.dumps(
            [{"name": "Equals", "control_type": "Button", "x": 350, "y": 550, "left": 300, "top": 500, "width": 100, "height": 100, "automation_id": "equalButton"}]
        )
        fake_proc = subprocess.CompletedProcess(args=[], returncode=0, stdout=fake_stdout, stderr="")
        with patch("skydive_agy.uia_win32.focus_window", return_value=fake_win):
            win_meta, elems = query_window_elements("Calculator", runner=lambda *a, **k: fake_proc)
        self.assertEqual(win_meta["title"], "Calculator")
        self.assertEqual(len(elems), 1)
        self.assertEqual(elems[0].name, "Equals")


if __name__ == "__main__":
    unittest.main()
