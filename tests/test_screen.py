import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from skydive_agy.screen import ScreenObserver, compute_frame_diff_ratio


class TestScreen(unittest.TestCase):
    def test_diff_ratio_identical_and_changed(self) -> None:
        a = np.zeros((20, 20, 3), dtype=np.uint8)
        b = np.full((20, 20, 3), 255, dtype=np.uint8)
        self.assertEqual(compute_frame_diff_ratio(a, a), 0.0)
        self.assertEqual(compute_frame_diff_ratio(a, b), 1.0)
        self.assertEqual(compute_frame_diff_ratio(None, a), 1.0)

    def test_observer_captures_and_prunes_ring_buffer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            frames_dir = Path(tmp) / "frames"
            colors = [(0, 0, 0), (10, 20, 30), (200, 100, 50), (255, 255, 255)]
            idx = 0

            def fake_grab() -> Image.Image:
                nonlocal idx
                img = Image.new("RGB", (100, 60), color=colors[idx % len(colors)])
                idx += 1
                return img

            obs = ScreenObserver(frames_dir, max_frames_kept=2, grab_fn=fake_grab)
            frames = [obs.capture() for _ in range(4)]
            self.assertEqual(frames[0].changed_ratio, 1.0)
            self.assertGreater(frames[1].changed_ratio, 0.0)
            remaining = list(frames_dir.glob("frame_*.png"))
            self.assertEqual(len(remaining), 2)


if __name__ == "__main__":
    unittest.main()
