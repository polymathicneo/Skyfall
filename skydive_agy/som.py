"""Set-of-Marks (SoM) hybrid visual grounding annotator (OmniParser / UFO² pattern).

Stamps high-contrast numbered badges (`1`, `2`, `3`, ...) onto interactive UI elements
returned by Windows UI Automation so any VLM (Antigravity Gemini or local Qwen2.5-VL) can
emit `click-mark <id>` instead of guessing raw multi-monitor coordinates.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PIL import Image, ImageDraw, ImageFont

from .safety import redact_sensitive_text

if TYPE_CHECKING:
    from .uia_win32 import UIElementInfo

_FONT_CACHE: dict[int, ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}


def _get_badge_font(size: int = 13) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    cached = _FONT_CACHE.get(size)
    if cached is not None:
        return cached
    candidates = (
        r"C:\Windows\Fonts\segoeuib.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\consolab.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
    )
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont | None = None
    for path in candidates:
        if Path(path).is_file():
            try:
                font = ImageFont.truetype(path, size=size)
                break
            except Exception:
                continue
    if font is None:
        font = ImageFont.load_default()
    _FONT_CACHE[size] = font
    return font

_TYPE_COLORS: dict[str, str] = {
    "Button": "#8B5CF6",
    "Hyperlink": "#06B6D4",
    "TabItem": "#06B6D4",
    "Edit": "#F59E0B",
    "ComboBox": "#F59E0B",
    "MenuItem": "#10B981",
    "ListItem": "#10B981",
    "CheckBox": "#EC4899",
    "RadioButton": "#EC4899",
}
_DEFAULT_COLOR = "#10B981"


@dataclass(frozen=True)
class SomMark:
    """Single numbered Set-of-Marks entry mapping a visual badge back to physical screen coords."""

    mark_id: int
    name: str
    control_type: str
    screen_x: int
    screen_y: int
    img_box: tuple[int, int, int, int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def annotate_set_of_marks(
    image: Image.Image,
    elements: list[UIElementInfo],
    *,
    origin_x: int = 0,
    origin_y: int = 0,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
    max_marks: int = 60,
    dedup_radius_px: int = 6,
) -> tuple[Image.Image, list[SomMark]]:
    """Draw numbered bounding-box badges for visible elements onto a copy of `image`."""
    annotated = image.copy() if image.mode == "RGB" else image.convert("RGB")
    draw = ImageDraw.Draw(annotated)
    w, h = annotated.size
    inv_sx = 1.0 / (scale_x if scale_x > 0 else 1.0)
    inv_sy = 1.0 / (scale_y if scale_y > 0 else 1.0)

    marks: list[SomMark] = []
    seen_centers: list[tuple[int, int]] = []
    cap = max(1, int(max_marks))

    for el in elements:
        if len(marks) >= cap:
            break
        ix1 = int(round((el.left - origin_x) * inv_sx))
        iy1 = int(round((el.top - origin_y) * inv_sy))
        ix2 = int(round((el.left + el.width - origin_x) * inv_sx))
        iy2 = int(round((el.top + el.height - origin_y) * inv_sy))

        # Clip to image bounds and skip tiny/invisible slivers.
        cx1 = max(0, min(ix1, w - 1))
        cy1 = max(0, min(iy1, h - 1))
        cx2 = max(0, min(ix2, w - 1))
        cy2 = max(0, min(iy2, h - 1))
        if (cx2 - cx1) < 4 or (cy2 - cy1) < 4:
            continue

        # Deduplicate near-identical centers (e.g. nested icon + button wrappers).
        mcx = (cx1 + cx2) // 2
        mcy = (cy1 + cy2) // 2
        if any(math.hypot(mcx - sx, mcy - sy) <= dedup_radius_px for sx, sy in seen_centers):
            continue
        seen_centers.append((mcx, mcy))

        mark_id = len(marks) + 1
        color = _TYPE_COLORS.get(el.control_type, _DEFAULT_COLOR)

        draw.rectangle([cx1, cy1, cx2, cy2], outline=color, width=2)
        tag = str(mark_id)
        font = _get_badge_font(13)
        tb = draw.textbbox((0, 0), tag, font=font)
        tw = max(8, tb[2] - tb[0])
        th = max(10, tb[3] - tb[1])
        pad_x, pad_y = 5, 3
        badge_w = tw + pad_x * 2
        badge_h = th + pad_y * 2
        bx1 = max(0, min(cx1, max(0, w - 1 - badge_w)))
        by1 = max(0, cy1 - badge_h if cy1 >= badge_h else cy1)
        bx2 = min(w - 1, bx1 + badge_w)
        by2 = min(h - 1, by1 + badge_h)
        draw.rectangle([bx1, by1, bx2, by2], fill="#111318", outline=color, width=2)
        draw.text((bx1 + pad_x - tb[0], by1 + pad_y - tb[1]), tag, fill="#FFFFFF", font=font)

        marks.append(
            SomMark(
                mark_id=mark_id,
                name=redact_sensitive_text(el.name),
                control_type=el.control_type,
                screen_x=int(el.x),
                screen_y=int(el.y),
                img_box=(cx1, cy1, cx2, cy2),
            )
        )

    return annotated, marks


def save_som_marks(path: Path, marks: list[SomMark], window_title: str = "") -> None:
    """Persist the latest redacted mark-ID -> screen-coordinate table."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "window_title": redact_sensitive_text(window_title),
        "count": len(marks),
        "marks": [m.to_dict() for m in marks],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_som_marks(path: Path) -> list[SomMark]:
    """Load persisted Set-of-Marks entries (returns [] if missing or unreadable)."""
    if not path.is_file():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        rows = raw.get("marks", []) if isinstance(raw, dict) else []
        marks: list[SomMark] = []
        for row in rows:
            box = row.get("img_box", [0, 0, 0, 0])
            marks.append(
                SomMark(
                    mark_id=int(row["mark_id"]),
                    name=str(row.get("name", "")),
                    control_type=str(row.get("control_type", "")),
                    screen_x=int(row["screen_x"]),
                    screen_y=int(row["screen_y"]),
                    img_box=(int(box[0]), int(box[1]), int(box[2]), int(box[3])),
                )
            )
        return marks
    except Exception:
        return []


def lookup_som_mark(path: Path, mark_id: int) -> SomMark | None:
    """Look up a single numbered mark from the saved SoM registry."""
    target = int(mark_id)
    for mark in load_som_marks(path):
        if mark.mark_id == target:
            return mark
    return None
