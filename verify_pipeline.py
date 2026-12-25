"""Approval-gated staged verification harness for Skydive-AGY.

Each stage can be run independently so the user can approve harmless checks before
any real screen capture or live OS input occurs.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import threading
import time
from pathlib import Path

from skydive_agy.adapters import AgyCliAdapter
from skydive_agy.config import AssistantConfig
from skydive_agy.input_win32 import Win32InputController
from skydive_agy.safety import ExecutionControl, redact_sensitive_text
from skydive_agy.screen import (
    ScreenObserver,
    ensure_dpi_aware,
    enumerate_monitors,
    get_virtual_screen_bounds,
    image_point_to_screen,
)
from skydive_agy.voice import WindowsSpeechFallbackEngine

STAGE_DESCRIPTIONS: dict[str, str] = {
    "displays": "Read-only check of attached monitors, DPI scaling, and virtual desktop mapping (no screen capture, no OS input).",
    "synthetic-schema": "Runs `agy.exe --json-schema` against `.runtime/verify_synthetic.png` to verify Carbon/Helium structured action output and TEST BUTTON 42 coordinate grounding (no real screen capture, no OS input).",
    "cancel-override": "Simulates Pause/Resume, Stop, and >25px physical mouse override in dry-run mode (no screen capture, no OS input).",
    "dry-run-capture": "Captures ONE real screenshot frame (purged automatically on exit) and calls `agy.exe` in dry-run mode (zero OS input).",
    "voice-fallback": "Checks Windows Speech Fallback (NOT native Antigravity voice) availability and optionally speaks a short test line with `--speak`.",
    "notepad-harmless": "Opens Notepad and types 'Skydive-AGY harmless test' without saving or touching user files.",
}


def stage_displays() -> int:
    ensure_dpi_aware()
    bounds = get_virtual_screen_bounds()
    monitors = enumerate_monitors()
    print("=== STAGE: displays (read-only) ===")
    print(f"Virtual bounds: {bounds.width}x{bounds.height} @ ({bounds.left}, {bounds.top})")
    for m in monitors:
        role = "primary" if m.is_primary else "secondary"
        sample_img_x = (m.left - bounds.left) + (m.width // 2)
        sample_img_y = (m.top - bounds.top) + (m.height // 2)
        mapped = image_point_to_screen(sample_img_x, sample_img_y, bounds.left, bounds.top)
        print(
            f"- {m.device} [{role}]: {m.width}x{m.height} @ ({m.left},{m.top}), "
            f"DPI={m.dpi_x} ({m.scale_percent}%) | center img({sample_img_x},{sample_img_y}) -> screen{mapped}"
        )
    return 0


def stage_synthetic_schema(config: AssistantConfig) -> int:
    from verify_agy_vision import generate_synthetic_image

    img_path = generate_synthetic_image(config.runtime_dir / "verify_synthetic.png")
    adapter = AgyCliAdapter(config)
    result = adapter.verify_synthetic_action_schema(img_path)
    print(json.dumps(dataclasses.asdict(result), indent=2))
    print("\n=== SUMMARY ===")
    print(result.summary)
    return 0


def stage_cancel_override() -> int:
    print("=== STAGE: cancel-override (simulated, zero OS input) ===")
    ctrl = ExecutionControl()
    ctrl.pause("Simulated pause")
    resumed_ok = False

    def _resume_soon() -> None:
        nonlocal resumed_ok
        time.sleep(0.15)
        ctrl.resume()
        resumed_ok = True

    t = threading.Thread(target=_resume_soon, daemon=True)
    t.start()
    unblocked = ctrl.wait_if_paused(poll_sec=0.02)
    t.join(timeout=1.0)
    print(f"Pause -> Resume unblocked: {unblocked and resumed_ok}")

    ctrl.reset()
    triggered = ctrl.check_physical_mouse_override((500, 500), (540, 500), threshold_px=25)
    print(f"Physical mouse override (>25px) stopped execution: {triggered} (reason={ctrl.override_reason})")
    ctrl.reset()
    ctrl.stop("Simulated Esc")
    print(f"Stop/Esc blocks execution: {not ctrl.wait_if_paused()}")
    return 0


def stage_dry_run_capture(config: AssistantConfig) -> int:
    print("=== STAGE: dry-run-capture (1 real frame, auto-purged, zero OS input) ===")
    observer = ScreenObserver(
        config.frames_dir,
        max_frames_kept=1,
        all_screens=config.capture_all_screens,
    )
    adapter = AgyCliAdapter(config)
    try:
        frame = observer.capture()
        print(f"Captured frame: {frame.width}x{frame.height}, origin=({frame.origin_x},{frame.origin_y})")
        step = adapter.plan_step(
            "Briefly describe what is visible and return a single highlight action at a safe visible area with done=true.",
            frame,
            [],
            step_index=1,
        )
        print("Spoken response:", redact_sensitive_text(step.spoken_response))
        print("Status summary:", redact_sensitive_text(step.status_summary))
        print("Done:", step.done)
        print("Actions:", redact_sensitive_text(json.dumps([dataclasses.asdict(a) for a in step.actions])))
    finally:
        removed = observer.cleanup()
        print(f"Purged {removed} captured frame file(s) from {config.frames_dir}")
    return 0


def stage_voice_fallback(speak: bool) -> int:
    print("=== STAGE: voice-fallback (Windows Speech Fallback — NOT native Antigravity voice) ===")
    engine = WindowsSpeechFallbackEngine()
    st = engine.status()
    print(json.dumps(dataclasses.asdict(st), indent=2))
    if speak and st.tts_available:
        print("Speaking test phrase via Windows Speech Fallback...")
        engine.speak_async("Skydive Windows speech fallback check.")
        time.sleep(2.5)
    return 0


def stage_notepad_harmless(config: AssistantConfig) -> int:
    print("=== STAGE: notepad-harmless (live Notepad launch + harmless typing, no save) ===")
    control = ExecutionControl()
    act = Win32InputController(
        dry_run=False,
        control=control,
        override_threshold_px=config.physical_mouse_override_px,
        use_virtual_screen=config.capture_all_screens,
        redact_logs=True,
    )
    act.open_app("notepad")
    time.sleep(1.5)
    act.type_text("Skydive-AGY harmless test (not saved).")
    print("Action history:", act.history)
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Staged verification harness for Skydive-AGY.")
    parser.add_argument(
        "--stage",
        choices=list(STAGE_DESCRIPTIONS.keys()),
        default=None,
        help="Run a specific approved stage. Omit to list descriptions without running anything.",
    )
    parser.add_argument("--primary-screen-only", action="store_true")
    parser.add_argument("--model", default=None, help="Explicit model override for synthetic-schema or dry-run-capture (no silent switch).")
    parser.add_argument("--speak", action="store_true", help="Used with --stage voice-fallback to play a short TTS check.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.stage is None:
        print("=== Skydive-AGY Staged Verification Options (nothing executed) ===")
        for name, desc in STAGE_DESCRIPTIONS.items():
            print(f"  --stage {name:<18} {desc}")
        return 0

    config = AssistantConfig(
        capture_all_screens=not args.primary_screen_only,
        model=args.model,
    )
    if args.stage == "displays":
        return stage_displays()
    if args.stage == "synthetic-schema":
        return stage_synthetic_schema(config)
    if args.stage == "cancel-override":
        return stage_cancel_override()
    if args.stage == "dry-run-capture":
        return stage_dry_run_capture(config)
    if args.stage == "voice-fallback":
        return stage_voice_fallback(speak=args.speak)
    if args.stage == "notepad-harmless":
        return stage_notepad_harmless(config)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
