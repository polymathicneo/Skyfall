import unittest

from skydive_agy.ui import FloatingHUD


class TestUISmoke(unittest.TestCase):
    def test_hud_and_pointer_overlay_initialize_and_destroy_cleanly(self) -> None:
        hud = FloatingHUD(
            on_submit=lambda _t: None,
            on_mic=lambda: None,
            on_pause_toggle=lambda: None,
            on_stop=lambda: None,
            voice_label="Windows Speech Fallback (not native Antigravity voice)",
            withdraw=True,
        )
        try:
            self.assertEqual(hud.quit_btn.cget("text"), "×")
            self.assertEqual(hud.collapse_btn.cget("text"), "−")
            self.assertEqual(hud.orb_close_btn.cget("text"), "×")
            hud.set_notice("Smoke test message", risk=False)
            hud.show_pointer(100, 120, "Test Pointer")
            hud.show_box((20, 20, 140, 80), "Test Box", risk=True)
            hud.pointer_overlay.show_agent_cursor(200, 220, "AI Test")
            hud.pointer_overlay.pulse_click(200, 220)
            self.assertTrue(hud.pointer_overlay.canvas.find_withtag("agent"))
            hud.root.update()
            hud.clear_overlay()
            hud.root.update()
        finally:
            hud.close()


if __name__ == "__main__":
    unittest.main()
