import unittest
from unittest.mock import patch

from skydive_agy.direct_bridge import execute_actions
from skydive_agy.input_win32 import Win32InputController, clamp_point, resolve_vk
from skydive_agy.models import DesktopAction


class TestInputWin32(unittest.TestCase):
    def test_word_display_names_resolve_without_new_document_switch(self) -> None:
        act = Win32InputController(dry_run=False)
        with (
            patch("skydive_agy.input_win32.sys.platform", "win32"),
            patch("skydive_agy.input_win32.os.startfile", create=True) as launch,
            patch("skydive_agy.input_win32.subprocess.Popen") as new_document,
        ):
            for name in ("Microsoft Word", "MS Word", "Word", "winword"):
                launch.reset_mock()
                act.open_app(name)
                launch.assert_called_once()
                self.assertTrue(launch.call_args.args[0].lower().endswith("winword.exe"))
            new_document.assert_not_called()

    def test_failed_launch_stops_before_typing(self) -> None:
        act = Win32InputController(dry_run=True)
        with patch.object(act, "open_app", side_effect=FileNotFoundError(2, "File not found")):
            result = execute_actions([
                DesktopAction(type="open_app", app_name="MissingApp"),
                DesktopAction(type="type_text", text="do not type"),
            ], dry_run=True, actuator=act)
        self.assertFalse(result["ok"])
        self.assertIn("Could not open MissingApp", result["reason"])
        self.assertEqual(result["executed"], [])
        self.assertEqual(act.history, [])

    def test_clamp_point(self) -> None:
        self.assertEqual(clamp_point(-10, 5000, 1920, 1080), (0, 1079))
        self.assertEqual(clamp_point(200, 300, 1920, 1080), (200, 300))

    def test_resolve_vk_known_and_unknown(self) -> None:
        self.assertEqual(resolve_vk("ctrl"), 0x11)
        self.assertEqual(resolve_vk("enter"), 0x0D)
        self.assertEqual(resolve_vk("a"), ord("A"))
        with self.assertRaises(ValueError):
            resolve_vk("nonexistent_key_xyz")

    def test_dry_run_records_all_actions_without_os_input(self) -> None:
        act = Win32InputController(dry_run=True)
        act.click(100, 200)
        act.double_click(120, 220)
        act.right_click(140, 240)
        act.drag(10, 20, 100, 200)
        act.scroll(-120, 50, 50)
        act.type_text("hi!")
        act.press_keys(["ctrl", "c"])
        act.open_app("notepad")
        joined = "\n".join(act.history)
        for token in ("click(", "double_click(", "right_click(", "drag(", "scroll(", "type_text(", "press_keys(", "open_app("):
            self.assertIn(token, joined)

    def test_live_press_keys_separates_modifiers_and_always_releases_on_error(self) -> None:
        from skydive_agy.input_win32 import KEYEVENTF_KEYUP

        batches: list[list[tuple[int, int]]] = []

        def _capture(inputs):
            batches.append([(int(i.u.ki.wVk), int(i.u.ki.dwFlags)) for i in inputs])
            return len(inputs)

        act = Win32InputController(dry_run=False)
        with patch("skydive_agy.input_win32.sys.platform", "win32"):
            with patch.object(act, "_vk_scan_flags", side_effect=lambda vk, key_up=False: (42, KEYEVENTF_KEYUP if key_up else 0)):
                with patch.object(act, "_send_inputs", side_effect=_capture):
                    with patch("skydive_agy.input_win32.time.sleep"):
                        act.press_keys(("ctrl", "n"))
        # 3 separate SendInput batches: modifier down -> key down/up -> modifier up
        self.assertEqual(len(batches), 3)
        self.assertEqual(batches[0], [(0x11, 0)])
        self.assertEqual(batches[1], [(ord("N"), 0), (ord("N"), KEYEVENTF_KEYUP)])
        self.assertEqual(batches[2], [(0x11, KEYEVENTF_KEYUP)])

        # Modifier MUST still be released in finally even if key SendInput fails
        err_batches: list[list[tuple[int, int]]] = []

        def _fail_second(inputs):
            err_batches.append([(int(i.u.ki.wVk), int(i.u.ki.dwFlags)) for i in inputs])
            if len(err_batches) == 2:
                raise RuntimeError("SendInput failed")
            return len(inputs)

        with patch("skydive_agy.input_win32.sys.platform", "win32"):
            with patch.object(act, "_vk_scan_flags", side_effect=lambda vk, key_up=False: (42, KEYEVENTF_KEYUP if key_up else 0)):
                with patch.object(act, "_send_inputs", side_effect=_fail_second):
                    with patch("skydive_agy.input_win32.time.sleep"):
                        with self.assertRaises(RuntimeError):
                            act.press_keys(("ctrl", "n"))
        self.assertEqual(len(err_batches), 3)
        self.assertEqual(err_batches[2], [(0x11, KEYEVENTF_KEYUP)])


if __name__ == "__main__":
    unittest.main()
