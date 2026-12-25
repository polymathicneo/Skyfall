"""Verify whether the supported Antigravity CLI (`agy.exe`) can inspect a harmless synthetic image."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

from PIL import Image, ImageDraw

from skydive_agy.adapters.agy_cli import AgyCliAdapter
from skydive_agy.config import AssistantConfig


def generate_synthetic_image(output_path: Path) -> Path:
    """Create a harmless synthetic test PNG with unmistakable shapes and text."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (640, 360), color=(24, 28, 36))
    draw = ImageDraw.Draw(img)
    # Bright blue rectangle with clear text label
    draw.rectangle((48, 80, 340, 170), fill=(30, 130, 240), outline=(255, 255, 255), width=3)
    draw.text((88, 118), "TEST BUTTON 42", fill=(255, 255, 255))
    # Solid green circle on the right
    draw.ellipse((420, 90, 560, 230), fill=(34, 197, 94), outline=(255, 255, 255), width=3)
    img.save(output_path, format="PNG")
    return output_path


def main() -> int:
    config = AssistantConfig()
    img_path = generate_synthetic_image(config.runtime_dir / "verify_synthetic.png")
    adapter = AgyCliAdapter(config)
    result = adapter.verify_synthetic_image(img_path)
    print(json.dumps(dataclasses.asdict(result), indent=2))
    print("\n=== SUMMARY ===")
    print(result.summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
