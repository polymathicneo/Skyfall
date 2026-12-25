import unittest

from skydive_agy.models import DesktopAction
from skydive_agy.safety import ExecutionControl, assess_action


class TestSafety(unittest.TestCase):
    def test_low_risk_highlight_does_not_confirm(self) -> None:
        res = assess_action(DesktopAction(type="highlight", x=10, y=20, label="Button"))
        self.assertFalse(res.requires_confirmation)
        self.assertEqual(res.risk_level, "low")

    def test_high_risk_shell_app_requires_confirmation(self) -> None:
        res = assess_action(DesktopAction(type="open_app", app_name="powershell.exe"))
        self.assertTrue(res.requires_confirmation)
        self.assertEqual(res.risk_level, "high")

    def test_destructive_key_combo_requires_confirmation(self) -> None:
        res = assess_action(DesktopAction(type="press_keys", keys=("shift", "delete")))
        self.assertTrue(res.requires_confirmation)
        self.assertEqual(res.risk_level, "high")

    def test_consequential_keyword_requires_confirmation(self) -> None:
        res = assess_action(DesktopAction(type="click", x=10, y=20, label="Submit payment"))
        self.assertTrue(res.requires_confirmation)
        self.assertEqual(res.risk_level, "medium")

    def test_consequential_keyword_inflections_and_benign_words(self) -> None:
        risky_labels = (
            "deleting file",
            "Confirm deletion",
            "bulk deletions",
            "deleted items",
            "removes cache",
            "removing account",
            "account removal",
            "erasing disk",
            "formatting drive",
            "formatted volume",
            "uninstalling app",
            "uninstalled package",
            "shut down PC",
            "shuts down computer",
            "shut-down now",
            "shutting down",
            "erasures",
            "uninstallations",
            "submittals",
            "wipe disk",
            "wiping drive",
            "destroy data",
            "destroying files",
            "purge logs",
            "purging cache",
            "empty recycle bin",
            "factory reset",
            "sign-out",
            "signout",
            "log-out",
            "restarting service",
            "rebooting now",
            "purchasing plan",
            "purchased item",
            "buying credits",
            "bought license",
            "paying invoice",
            "paid balance",
            "view payments",
            "transferring funds",
            "sending email",
            "sent messages",
            "submitting form",
            "submitted order",
            "final submission",
            "publishing post",
            "deploying build",
            "new deployment",
            "signing out",
            "logging out",
            "logout",
            "manage passwords",
            "credentials list",
            "API tokens",
            "app secrets",
        )
        for label in risky_labels:
            with self.subTest(risky=label):
                res = assess_action(DesktopAction(type="click", x=10, y=20, label=label))
                self.assertTrue(res.requires_confirmation, f"Expected block for {label!r}")
                self.assertEqual(res.risk_level, "medium")

        benign_labels = (
            "Eraser",
            "Information",
            "Reformation",
            "Seven",
            "Equals",
            "Sender",
            "Payload",
            "New tab",
            "Brush",
            "Wireless settings",
            "Reset zoom",
            "Undo",
            "Cancel",
        )
        for label in benign_labels:
            with self.subTest(benign=label):
                res = assess_action(DesktopAction(type="click", x=10, y=20, label=label))
                self.assertFalse(res.requires_confirmation, f"Unexpected block for {label!r}")
                self.assertEqual(res.risk_level, "low")

    def test_model_flag_requires_confirmation(self) -> None:
        res = assess_action(
            DesktopAction(type="click", x=5, y=5, requires_confirmation=True, reason="Risky click")
        )
        self.assertTrue(res.requires_confirmation)
        self.assertEqual(res.reason, "Risky click")

    def test_physical_mouse_override_stops_control(self) -> None:
        ctrl = ExecutionControl()
        self.assertFalse(ctrl.check_physical_mouse_override((100, 100), (110, 108), threshold_px=25))
        self.assertFalse(ctrl.stopped)
        self.assertTrue(ctrl.check_physical_mouse_override((100, 100), (150, 100), threshold_px=25))
        self.assertTrue(ctrl.stopped)
        self.assertIsNotNone(ctrl.override_reason)


if __name__ == "__main__":
    unittest.main()
