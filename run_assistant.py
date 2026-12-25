"""CLI entry point for the Skydive-inspired Antigravity Windows desktop assistant."""

from __future__ import annotations

import argparse
import sys

from skydive_agy.adapters import (
    AgyCliAdapter,
    AgyStreamCliAdapter,
    AntigravitySdkAdapter,
    GeminiLiveWebSocketAdapter,
    LocalOpenAIAdapter,
    ScriptedDemoAdapter,
)
from skydive_agy.dual_agent import DualAgentRuntime
from skydive_agy.live_session import LiveDictationRouter
from skydive_agy.config import EXECUTION_PROFILES, PROFILE_ORDER, AssistantConfig
from skydive_agy.controller import DesktopAssistantController
from skydive_agy.input_win32 import Win32InputController
from skydive_agy.safety import ExecutionControl
from skydive_agy.screen import (
    ScreenObserver,
    ensure_dpi_aware,
    enumerate_monitors,
    get_screen_size,
    get_virtual_screen_bounds,
)
from skydive_agy.ui import FloatingHUD
from skydive_agy.voice import NullVoiceEngine, WindowsSpeechFallbackEngine


def build_adapter(config: AssistantConfig):
    if config.adapter == "demo":
        return ScriptedDemoAdapter()
    if config.adapter == "gemini-live":
        return GeminiLiveWebSocketAdapter(config)
    if config.adapter == "local-vlm":
        return LocalOpenAIAdapter(config)
    if config.transport == "stream-json":
        return AgyStreamCliAdapter(config)
    return AgyCliAdapter(config)


def build_voice(config: AssistantConfig):
    if config.voice_backend == "none":
        return NullVoiceEngine()
    return WindowsSpeechFallbackEngine(preferred_voice_hint=config.preferred_voice_hint)


def run_health_check(config: AssistantConfig) -> int:
    ensure_dpi_aware()
    w, h = get_screen_size()
    bounds = get_virtual_screen_bounds()
    monitors = enumerate_monitors()
    adapter = build_adapter(config)
    sdk_stub = AntigravitySdkAdapter()
    voice = build_voice(config)

    adapter_health = adapter.health_check()
    sdk_health = sdk_stub.health_check()
    voice_status = voice.status()

    print("=== Skydive-AGY Environment & Adapter Check ===")
    print(f"Python: {sys.version.split()[0]}")
    print(f"Primary screen (DPI-aware): {w}x{h}")
    print(f"Virtual desktop bounds: {bounds.width}x{bounds.height} @ ({bounds.left},{bounds.top})")
    print(f"Capture all screens: {config.capture_all_screens}")
    for m in monitors:
        role = "primary" if m.is_primary else "secondary"
        print(f"  Monitor {m.device} [{role}]: {m.width}x{m.height} @ ({m.left},{m.top}), DPI={m.dpi_x} ({m.scale_percent}%)")
    print(f"Profile: {config.profile} ({EXECUTION_PROFILES.get(config.profile, {}).get('label', config.profile)})")
    print(f"Dry-run mode: {config.dry_run}")
    print(f"Turbo mode: {config.turbo} (action_delay={config.action_delay_sec}s, glide={config.cursor_glide_sec}s; high-risk ALWAYS confirms)")
    print(f"Transport: {config.transport}")
    print(f"Retention: max_frames_kept={config.max_frames_kept}, purge_frames_on_exit={config.purge_frames_on_exit}, redact_logs={config.redact_logs}")
    print(f"Model routing: orchestrator={config.orchestrator_model}, executor={config.executor_model}, override={config.model}")
    if isinstance(adapter, (AgyCliAdapter, AgyStreamCliAdapter)):
        cat_ok, cat_msg = adapter.verify_requested_models_in_catalog() if hasattr(adapter, "verify_requested_models_in_catalog") else (False, "catalog check unavailable on stream adapter")
        print(f"  catalog_check: ok={cat_ok} — {cat_msg}")
    print(f"Active adapter: {adapter_health.name}")
    print(f"  ready: {adapter_health.ready}")
    print(f"  authenticated: {adapter_health.authenticated}")
    print(f"  uses_existing_agy_quota: {adapter_health.uses_existing_agy_quota}")
    print(f"  details: {adapter_health.details}")
    if adapter_health.action_required:
        print(f"  action_required: {adapter_health.action_required}")
    print(f"Python SDK adapter stub: ready={sdk_health.ready} ({sdk_health.details})")
    ws_health = GeminiLiveWebSocketAdapter(config).health_check()
    print(f"Gemini Live WS adapter: ready={ws_health.ready}, uses_existing_agy_quota={ws_health.uses_existing_agy_quota} ({ws_health.details})")
    print(f"Voice backend: {voice_status.display_label}")
    print(f"  is_native_antigravity_voice: {voice_status.is_native_antigravity_voice}")
    print(f"  tts_available: {voice_status.tts_available}")
    print(f"  stt_available: {voice_status.stt_available}")
    print(f"  details: {voice_status.details}")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Windows desktop assistant inspired by Skydive, using Antigravity CLI (no MCP)."
    )
    parser.add_argument("--adapter", choices=["agy", "gemini-live", "local-vlm", "demo"], default="agy")
    parser.add_argument("--live-model", default="models/gemini-live-1", help="Model for --adapter gemini-live (requires separate GEMINI_API_KEY).")
    parser.add_argument("--local-model", default="qwen3-vl:2b", help="Model ID for --adapter local-vlm (Ollama/LM Studio/vLLM; separate from Antigravity quota).")
    parser.add_argument("--local-url", default="http://127.0.0.1:11434/v1", help="Base URL for --adapter local-vlm.")
    parser.add_argument("--local-api", choices=["auto", "ollama", "openai"], default="auto", help="Wire API for --adapter local-vlm (auto uses native Ollama /api/chat on loopback :11434).")
    parser.add_argument("--transport", choices=["print", "stream-json"], default=None, help="CLI transport mode for `agy` adapter (defaults to stream-json with --dual-agent, else print).")
    parser.add_argument("--dual-agent", action="store_true", help="Run two-agent pipeline: ObserverAgent (continuous screen/voice) + ExecutorAgent (warm fast execution).")
    parser.add_argument("--no-auto-listen", action="store_true", help="In --dual-agent mode, do not grab the microphone automatically on launch (use Mic / Live Dictate buttons when ready).")
    parser.add_argument("--observer-fps", type=float, default=1.5, help="Background screen watch FPS in --dual-agent mode.")
    parser.add_argument("--profile", choices=list(PROFILE_ORDER), default="balanced", help="Execution profile: balanced (Carbon->Helium), fastest (Helium+Turbo), or neon-helium.")
    parser.add_argument("--fastest", action="store_true", help="Shorthand for --profile fastest (Helium Medium + Turbo).")
    parser.add_argument("--dry-run", action="store_true", help="Log actions without injecting real OS input.")
    parser.add_argument("--turbo", action="store_true", help="Fast actuation and auto-proceed low/medium actions (high-risk actions ALWAYS require confirmation).")
    parser.add_argument("--max-steps", type=int, default=12, help="Maximum planning steps per request.")
    parser.add_argument("--once", default=None, help="Run a single request through the live HUD/overlay and exit when done.")
    parser.add_argument(
        "--voice-backend",
        choices=["windows-fallback", "none"],
        default="windows-fallback",
        help="Voice backend (windows-fallback is separate from native Antigravity voice).",
    )
    parser.add_argument("--model", default=None, help="Optional single model override passed to `agy.exe --model`.")
    parser.add_argument("--orchestrator-model", default="gemini-4-carbon-medium", help="Model for initial planning/replan steps.")
    parser.add_argument("--executor-model", default="gemini-helium-medium", help="Model for follow-up execution steps.")
    parser.add_argument("--effort", default=None, help="Optional reasoning effort passed to `agy.exe --effort`.")
    parser.add_argument("--primary-screen-only", action="store_true", help="Capture primary monitor instead of all screens.")
    parser.add_argument("--keep-frames", action="store_true", help="Keep captured frames after a task ends (debugging only).")
    parser.add_argument("--check", action="store_true", help="Print health check and exit.")
    return parser.parse_args(argv)


def _format_mode_summary(config: AssistantConfig, dual_agent: bool = False) -> str:
    mode = "DRY-RUN" if config.dry_run else "LIVE"
    turbo_tag = " TURBO" if config.turbo else ""
    dual_tag = " DUAL-AGENT" if dual_agent else ""
    if config.adapter == "demo":
        return f"[{mode}{turbo_tag}{dual_tag}] adapter=demo (no quota)"
    if config.adapter == "gemini-live":
        return f"[{mode}{turbo_tag}{dual_tag}] gemini-live {config.live_ws_model} (SEPARATE GEMINI_API_KEY)"
    if config.adapter == "local-vlm":
        return f"[{mode}{turbo_tag}{dual_tag}] local-vlm {config.local_vlm_model} ($0 local)"
    if config.model:
        return f"[{mode}{turbo_tag}{dual_tag}] {config.transport} model={config.model} (AGY quota)"
    return f"[{mode}{turbo_tag}{dual_tag}] {config.transport} {config.orchestrator_model}->{config.executor_model} (AGY quota)"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    chosen_profile = "fastest" if args.fastest else args.profile
    chosen_transport = args.transport or ("stream-json" if (args.dual_agent and args.adapter == "agy") else "print")
    config = AssistantConfig(
        adapter=args.adapter,
        transport=chosen_transport,
        profile=chosen_profile,
        live_ws_model=args.live_model,
        local_vlm_url=args.local_url,
        local_vlm_model=args.local_model,
        local_vlm_api=args.local_api,
        dry_run=args.dry_run,
        max_steps_per_request=max(1, int(args.max_steps)),
        voice_backend=args.voice_backend,
        effort=args.effort,
        capture_all_screens=not args.primary_screen_only,
        purge_frames_on_exit=not args.keep_frames,
    )
    profile_label = config.apply_profile(chosen_profile)
    if args.model:
        config.model = args.model
    if args.turbo:
        config.turbo = True
        config.action_delay_sec = 0.03
        config.cursor_glide_sec = 0.04
    if args.orchestrator_model and args.orchestrator_model != "gemini-4-carbon-medium":
        config.orchestrator_model = args.orchestrator_model
    if args.executor_model and args.executor_model != "gemini-helium-medium":
        config.executor_model = args.executor_model

    if args.check:
        return run_health_check(config)

    adapter = build_adapter(config)
    voice = build_voice(config)
    control = ExecutionControl()
    observer = ScreenObserver(
        config.frames_dir,
        max_frames_kept=config.max_frames_kept,
        all_screens=config.capture_all_screens,
    )
    actuator = Win32InputController(
        dry_run=config.dry_run,
        control=control,
        override_threshold_px=config.physical_mouse_override_px,
        use_virtual_screen=config.capture_all_screens,
        redact_logs=config.redact_logs,
        default_glide_sec=config.cursor_glide_sec,
    )

    mode_summary = _format_mode_summary(config, dual_agent=args.dual_agent)

    def _cycle_profile() -> tuple[str, str]:
        idx = PROFILE_ORDER.index(config.profile) if config.profile in PROFILE_ORDER else 0
        next_name = PROFILE_ORDER[(idx + 1) % len(PROFILE_ORDER)]
        new_label = config.apply_profile(next_name)
        actuator.default_glide_sec = config.cursor_glide_sec
        return new_label, _format_mode_summary(config, dual_agent=args.dual_agent)

    controller_ref: list[DesktopAssistantController] = []
    runtime_ref: list[DualAgentRuntime] = []
    dictation_router = LiveDictationRouter(
        actuator=actuator,
        control=control,
        on_notice=lambda m, r: hud.set_notice(m, r),
        on_stop_requested=lambda: voice.stop_continuous_listen(),
    )

    def _handle_submit(text: str) -> None:
        if runtime_ref:
            runtime_ref[0].submit(text, source="text")
        else:
            controller_ref[0].start_request_async(text)

    def _handle_stop() -> None:
        voice.stop_continuous_listen()
        dictation_router.active = False
        if runtime_ref:
            runtime_ref[0].controller.stop("Stopped by user.")
        else:
            controller_ref[0].stop("Stopped by user.")

    def _toggle_live_dictate() -> bool:
        if dictation_router.active:
            dictation_router.active = False
            voice.stop_continuous_listen()
            hud.set_notice("Live Dictate stopped.", False)
            return False
        control.reset()
        started = voice.start_continuous_listen(
            on_transcript=dictation_router.handle_transcript,
            on_error=lambda err: hud.set_notice(f"Live Dictate error (Win Fallback): {err}", True),
        )
        dictation_router.active = started
        if started:
            hud.set_notice(
                "Live Dictate ON via Windows Speech Fallback (not native Antigravity voice). Say 'stop' to end.",
                False,
            )
        else:
            hud.set_notice("Live Dictate unavailable on current voice backend.", True)
        return started

    hud = FloatingHUD(
        on_submit=_handle_submit,
        on_mic=lambda: controller_ref[0].trigger_voice_command_async(),
        on_pause_toggle=lambda: controller_ref[0].toggle_pause(),
        on_stop=_handle_stop,
        voice_label=voice.display_label,
        mode_summary=mode_summary,
        on_profile_cycle=_cycle_profile,
        profile_label=profile_label,
        on_live_dictate_toggle=_toggle_live_dictate,
    )
    controller = DesktopAssistantController(
        config=config,
        adapter=adapter,
        observer=observer,
        actuator=actuator,
        voice=voice,
        control=control,
        on_notice=hud.set_notice,
        on_pointer=hud.show_pointer,
        on_box=hud.show_box,
        on_clear_overlay=hud.clear_overlay,
        confirm_fn=hud.request_confirmation,
        on_paused=hud.set_paused,
        on_listening=hud.set_listening,
        on_paused_cursor=hud.show_paused_cursor,
    )
    controller_ref.append(controller)

    if args.dual_agent:
        runtime = DualAgentRuntime(controller=controller, observer_fps=args.observer_fps)
        runtime_ref.append(runtime)
        runtime.start(
            enable_voice_stream=(config.voice_backend != "none" and not args.no_auto_listen),
            prewarm_adapter=(config.adapter == "agy" and config.transport == "stream-json"),
        )

    health = adapter.health_check()
    if not health.ready:
        hud.set_notice(f"{health.details} {health.action_required}".strip(), risk=True)
    else:
        mode = "DRY-RUN" if config.dry_run else "LIVE"
        dual_label = " [DUAL-AGENT]" if args.dual_agent else ""
        hud.set_notice(f"Ready [{mode}]{dual_label} — {profile_label} | {voice.display_label}", risk=False)

    if args.once:
        import threading

        def _run_once() -> None:
            hist = controller.run_request(args.once)
            print("=== ONCE HISTORY ===")
            for line in hist:
                print(f"- {line}")
            print("=== ACTUATOR HISTORY ===")
            for line in actuator.history:
                print(f"- {line}")
            hud.schedule_close(1200)

        threading.Thread(target=_run_once, daemon=True).start()

    try:
        hud.run()
    finally:
        if runtime_ref:
            runtime_ref[0].stop(purge_frames=config.purge_frames_on_exit)
        voice.stop_continuous_listen()
        if hasattr(adapter, "close"):
            try:
                adapter.close()
            except Exception:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
