"""Launcher for Skydive-AGY Live: 4-tier Hybrid RTX GPU + Antigravity desktop assistant."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import threading
import time
from typing import Any

from skydive_agy.config import AssistantConfig
from skydive_agy.gpu_live import LocalGpuRealtimeRuntime
from skydive_agy.hybrid_bridge import HybridAntigravityBridge
from skydive_agy.local_voice import FasterWhisperVoiceEngine
from skydive_agy.models import DesktopAction
from skydive_agy.safety import SafetyAssessment, redact_sensitive_text


def _parse_language_allowlist(raw: str) -> tuple[str, ...]:
    items = [part.strip().lower() for part in (raw or "").split(",") if part.strip()]
    return tuple(items) if items else ("ne", "en")


def _gpu_summary() -> str:
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return proc.stdout.strip() or "(nvidia-smi empty)"
    except Exception as exc:
        return f"(unavailable: {exc})"


def run_check(
    config: AssistantConfig,
    whisper_model: str,
    language: str,
    speech_threshold: float = 0.005,
    brain_mode: str = "hybrid",
    single_model: bool = True,
    language_allowlist: tuple[str, ...] = ("ne", "en"),
    voice_task: str = "transcribe",
) -> int:
    from skydive_agy.adapters.gemini_live_webrtc import GeminiLiveWebRTCAdapter
    from skydive_agy.adapters.gemini_live_ws import GeminiLiveWebSocketAdapter
    from skydive_agy.adapters.local_openai import LocalOpenAIAdapter

    adapter = LocalOpenAIAdapter(config)
    vlm_health = adapter.health_check()
    bridge = HybridAntigravityBridge(config, single_model=single_model)
    agy_health = bridge.health_check()
    voice = FasterWhisperVoiceEngine(
        model_size=whisper_model,
        language=language,
        speech_threshold=speech_threshold,
        language_allowlist=language_allowlist,
        voice_task=voice_task,
    )
    voice_status = voice.status()

    pkgs = {}
    for mod in ("mss", "uiautomation", "faster_whisper", "sounddevice", "PIL", "numpy"):
        try:
            __import__(mod)
            pkgs[mod] = True
        except ImportError:
            pkgs[mod] = False

    print("=== Skydive Hybrid Local-GPU + Antigravity Readiness Check ===")
    print(f"Python: {sys.version.split()[0]} ({sys.executable})")
    print(f"Brain mode: {brain_mode}")
    print(f"GPU: {_gpu_summary()}")
    print(f"Packages: {pkgs}")
    print(f"Local VLM: ready={vlm_health.ready} api={adapter.api_mode} model={config.local_vlm_model} url={config.local_vlm_url}")
    print(f"  details: {vlm_health.details}")
    if vlm_health.action_required:
        print(f"  action_required: {vlm_health.action_required}")
    if config.model:
        routing_desc = f"model={config.model} (single_model={single_model})"
    elif single_model:
        routing_desc = f"single_model={config.executor_model}"
    else:
        routing_desc = f"dual_model: orchestrator={config.orchestrator_model}, executor={config.executor_model}"
    print(
        f"Antigravity Cloud Brain (`stream-json`): ready={agy_health.ready} "
        f"uses_existing_agy_quota={agy_health.uses_existing_agy_quota} ({routing_desc})"
    )
    print(f"  details: {agy_health.details}")
    if agy_health.action_required:
        print(f"  action_required: {agy_health.action_required}")
    print(f"Voice: {voice_status.display_label}")
    print(f"  stt_available={voice_status.stt_available} details={voice_status.details}")
    print(f"Live transport: {config.live_transport} (model={config.live_ws_model}, audio={config.live_audio}, fps={config.live_fps})")
    ws_health = GeminiLiveWebSocketAdapter(config).health_check()
    print(f"  Cloud Live WS (Free/Paid API Key): ready={ws_health.ready} ({ws_health.details})")
    try:
        rtc_health = GeminiLiveWebRTCAdapter(config).health_check()
        print(f"  Cloud Live WebRTC (Free/Paid API Key): ready={rtc_health.ready} ({rtc_health.details})")
    except Exception as exc:
        print(f"  Cloud Live WebRTC (Free/Paid API Key): ready=False ({exc})")
    print("Billing: $0 local GPU for Tiers 0-2; existing Antigravity quota only on Tier 3 escalation (zero MCP)")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Skydive-AGY Live: Hybrid RTX GPU + Antigravity desktop assistant.")
    mode_group = p.add_mutually_exclusive_group()
    mode_group.add_argument("--hud", action="store_true", help="Launch unified Skydive Win11 Floating HUD + persistent overlay.")
    mode_group.add_argument("--cli", action="store_true", help="Run in headless/CLI mode (default if neither --hud nor --cli is set).")

    p.add_argument("--model", default="qwen3-vl:2b", help="Local Ollama/vLLM VLM model ID.")
    p.add_argument("--url", default="http://127.0.0.1:11434/api", help="Loopback local VLM URL (Ollama `/api` or OpenAI `/v1`).")
    p.add_argument("--api", choices=["ollama", "openai", "auto"], default="ollama", help="Local VLM wire API (`ollama` native `/api/chat` avoids Qwen3 thinking hangs).")
    p.add_argument(
        "--whisper-model",
        choices=["large-v3-turbo", "small", "base", "tiny"],
        default="large-v3-turbo",
        help="faster-whisper model size (large-v3-turbo, small, base, tiny).",
    )
    p.add_argument("--language", default="auto", help="Whisper language (auto, ne, en).")
    p.add_argument("--language-allowlist", default="ne,en", help="Comma-separated allowed Whisper languages (default: ne,en).")
    p.add_argument("--voice-task", choices=["transcribe", "translate"], default="transcribe", help="Whisper task: transcribe or translate.")
    p.add_argument("--voice-to-agy", action="store_true", help="Direct AGY Voice: route voice transcripts straight to Antigravity Tier 3.")
    p.add_argument("--speech-threshold", type=float, default=0.005, help="RMS VAD speech trigger threshold (default 0.005).")
    p.add_argument("--stream-fps", type=float, default=6.0, help="Background RAM frame stream FPS (0 to disable).")
    p.add_argument("--max-width", type=int, default=960, help="Max width sent to local VLM (SoM badges stamped at this res).")
    p.add_argument("--crop-window", action="store_true", help="Crop capture strictly to the foreground window at grab time.")
    p.add_argument("--full-monitor", action="store_true", help="Disable smart in-RAM active-window cropping for Tier 2 VLM grounding.")
    p.add_argument("--no-som", action="store_true", help="Disable Set-of-Marks badges on RAM frames.")
    p.add_argument("--all-screens", action="store_true", help="Capture entire virtual desktop.")
    p.add_argument("--enable-tts", action="store_true", help="Speak responses via Windows SAPI fallback TTS.")
    p.add_argument("--dry-run", action="store_true", help="Do not inject OS input.")
    p.add_argument("--no-overlay", action="store_true", help="Disable Violet AI Cursor overlay.")
    p.add_argument("--text-only", action="store_true", help="Disable local microphone listener.")
    p.add_argument(
        "--brain",
        choices=["hybrid", "local", "antigravity"],
        default="hybrid",
        help="Planner routing: hybrid ($0 local + Tier 3 Antigravity escalation), local ($0 only), or antigravity.",
    )
    p.add_argument(
        "--agy-model",
        default=None,
        help="Optional single Antigravity model override for Tier 3 escalation (never silently switches).",
    )
    p.add_argument(
        "--agy-orchestrator-model",
        default="gemini-4-carbon-medium",
        help="Antigravity model for Tier 3 step 1 / planning in dual-model mode.",
    )
    p.add_argument(
        "--agy-executor-model",
        default="gemini-helium-medium",
        help="Antigravity model for Tier 3 single-model mode or follow-up steps.",
    )
    agy_mode_group = p.add_mutually_exclusive_group()
    agy_mode_group.add_argument(
        "--agy-single-model",
        action="store_true",
        help="Use a single warm Antigravity Tier 3 model session (default, avoids mid-task cold restarts).",
    )
    agy_mode_group.add_argument(
        "--agy-dual-model",
        action="store_true",
        help="Use two warm Antigravity Tier 3 slots (orchestrator + executor).",
    )
    p.add_argument(
        "--prewarm-agy",
        action="store_true",
        help="Pre-warm persistent `agy.exe stream-json` process on startup.",
    )
    p.add_argument(
        "--no-local-caption",
        action="store_true",
        help="Disable local `qwen3-vl:2b` visual scene summary when escalating to Antigravity.",
    )
    p.add_argument(
        "--agy-vision-fallback",
        action="store_true",
        help="Opt-in ephemeral PNG fallback for Antigravity when UIA marks are sparse/empty (auto-deleted).",
    )
    p.add_argument(
        "--max-steps",
        type=int,
        default=5,
        help="Maximum steps for Tier 3 multi-step Antigravity escalation.",
    )
    p.add_argument(
        "--live-transport",
        choices=["local", "ws", "webrtc"],
        default="local",
        help="Desktop-control transport: local (default $0 + AGY hybrid), ws (Gemini Live WebSocket), or webrtc (Live Interactions API).",
    )
    p.add_argument(
        "--live-model",
        default="gemini-live-1",
        help="Model for --live-transport ws/webrtc (e.g. gemini-live-1, gemini-live-duplex-1; never silently switches).",
    )
    p.add_argument(
        "--live-audio",
        action="store_true",
        help="Enable native AUDIO+TEXT response modality for --live-transport ws/webrtc.",
    )
    p.add_argument(
        "--live-fps",
        type=float,
        default=1.0,
        help="Screen frame streaming FPS for --live-transport ws/webrtc (default 1.0, capped at 1.0).",
    )
    p.add_argument(
        "--fast-reflexes",
        action="store_true",
        help="Allow zero-VLM Tier 0 reflexes (<50 ms) and Tier 1 UIA clicks (~40-140 ms) even in --brain antigravity mode.",
    )
    p.add_argument("--once", default=None, help="Run a single command, print JSON result, and exit.")
    p.add_argument("--benchmark-stream", action="store_true", help="Benchmark zero-disk RAM stream FPS for 2s and exit.")
    p.add_argument("--check", action="store_true", help="Print GPU/Ollama/Whisper readiness and exit.")
    return p.parse_args(argv)


def _format_action_summary(action: DesktopAction) -> str:
    if action.label:
        return action.label
    if action.type == "open_app" and action.app_name:
        return f"Open {action.app_name}"
    if action.type == "press_keys" and action.keys:
        return f"Press {'+'.join(action.keys)}"
    if action.type == "type_text" and action.text:
        return f"Type {redact_sensitive_text(action.text[:40])!r}"
    return action.type


def _run_hud(args: argparse.Namespace, config: AssistantConfig, allowlist: tuple[str, ...]) -> int:
    from skydive_agy.dual_agent import parse_barge_in_command, parse_confirmation_reply
    from skydive_agy.ui.hud import DEFAULT_VOICE_LABEL, FloatingHUD

    single_model = not args.agy_dual_model
    agy_bridge = HybridAntigravityBridge(config, single_model=single_model)

    stop_evt = threading.Event()
    voice_ref: list[FasterWhisperVoiceEngine | None] = [None]
    persistent_ws_ref: list[Any | None] = [None]
    runtime_ref: list[LocalGpuRealtimeRuntime | None] = [None]
    hud_ref: list[FloatingHUD | None] = [None]
    voice_listening = [False]
    live_ws_mic_on = [not args.text_only]

    def _stop_persistent_ws() -> None:
        sess = persistent_ws_ref[0]
        persistent_ws_ref[0] = None
        if sess is not None:
            try:
                sess.stop(timeout_sec=2.0)
            except Exception:
                pass

    def _start_persistent_ws() -> bool:
        from skydive_agy.adapters.gemini_live_persistent import PersistentGeminiLiveSession

        rt = runtime_ref[0]
        hud = hud_ref[0]
        if rt is None or hud is None:
            return False
        _stop_persistent_ws()
        if voice_ref[0] is not None:
            voice_ref[0].stop_continuous_listen()
            voice_listening[0] = False
        sess = PersistentGeminiLiveSession(
            rt.config,
            execute_action=rt.execute_persistent_live_action,
            frame_buffer=rt.frame_buffer,
            enable_mic=live_ws_mic_on[0],
            play_audio=True,
            on_audio_level=hud.set_audio_level,
            on_user_transcript=lambda txt: hud.set_notice(f"You: {txt}", risk=False),
            on_agent_text=lambda txt: hud.set_notice(txt, risk=False),
            on_status=lambda msg: hud.set_notice(msg, risk=False),
            on_error=lambda err: hud.set_notice(err, risk=True),
        )
        ok = sess.start(wait_sec=5.0)
        if ok:
            persistent_ws_ref[0] = sess
            hud.set_listening(live_ws_mic_on[0])
            hud.set_tier("tier-live-ws", sess.stats().connect_ms)
            return True
        hud.set_listening(False)
        hud.set_notice(sess.startup_error or "Could not connect persistent Live WS.", risk=True)
        return False

    def _dispatch_command(text: str, source: str) -> None:
        rt = runtime_ref[0]
        hud = hud_ref[0]
        if rt is None or hud is None:
            return
        preview = text.strip()[:72]
        prefix = "Heard" if source == "voice" else "Running"
        hud.set_notice(f"{prefix}: {preview} — Thinking...", risk=False)
        res = rt.barge_in_and_handle(text, source=source)
        hud.set_tier(res.tier, res.total_ms)
        if res.ok:
            msg = res.spoken_response or f"Done ({res.tier})."
            hud.set_notice(msg, risk=False)
            if args.enable_tts and voice_ref[0] is not None and res.spoken_response:
                voice_ref[0].speak_async(res.spoken_response)
        else:
            err = res.error or res.spoken_response or "Command stopped or failed."
            hud.set_notice(err, risk=True)

    def _submit_async(text: str, source: str) -> None:
        threading.Thread(target=_dispatch_command, args=(text, source), daemon=True).start()

    def _on_submit(text: str) -> None:
        hud = hud_ref[0]
        if hud is not None and hud.is_confirming:
            reply = parse_confirmation_reply(text)
            if reply is not None:
                hud.resolve_pending_confirmation(reply)
                hud.set_notice("Allowed." if reply else "Denied.", risk=not reply)
                return
        barge = parse_barge_in_command(text)
        if barge == "stop":
            _on_stop()
            return
        if barge == "pause":
            rt = runtime_ref[0]
            if rt is not None and not rt.control.paused:
                rt.toggle_pause()
            if hud is not None:
                hud.set_paused(True)
                hud.set_notice("Paused.", risk=False)
            return
        if barge == "resume":
            rt = runtime_ref[0]
            if rt is not None and rt.control.paused:
                rt.toggle_pause()
            if hud is not None:
                hud.set_paused(False)
                hud.set_notice("Resumed.", risk=False)
            return
        if persistent_ws_ref[0] is not None and persistent_ws_ref[0].is_connected:
            hud.set_notice(f"Live WS: {text.strip()[:72]}", risk=False)
            persistent_ws_ref[0].send_text(text)
            return
        _submit_async(text, "text")

    def _on_voice_transcript(text: str) -> None:
        hud = hud_ref[0]
        rt = runtime_ref[0]
        if hud is None or rt is None:
            return
        # 1. Resolve pending NoticePill confirmation BEFORE barge-in or _cmd_lock (deadlock-free).
        if hud.is_confirming:
            reply = parse_confirmation_reply(text)
            if reply is not None:
                hud.resolve_pending_confirmation(reply)
                hud.set_notice("Allowed by voice." if reply else "Denied by voice.", risk=not reply)
                return
        # 2. Check immediate voice barge-in controls without acquiring _cmd_lock.
        barge = parse_barge_in_command(text)
        if barge == "stop":
            hud.resolve_pending_confirmation(False)
            rt.trigger_barge_in("Stopped by voice barge-in.")
            hud.set_paused(False)
            hud.set_notice("Stopped by voice.", risk=False)
            return
        if barge == "pause":
            if not rt.control.paused:
                rt.toggle_pause()
            hud.set_paused(True)
            hud.set_notice("Paused by voice.", risk=False)
            return
        if barge == "resume":
            if rt.control.paused:
                rt.toggle_pause()
            hud.set_paused(False)
            hud.set_notice("Resumed by voice.", risk=False)
            return
        # 3. Clean voice exit phrase
        if text.strip().lower().rstrip(".!?") in {"quit", "exit", "stop assistant"}:
            _on_quit()
            return
        # 4. Run command on a worker thread so the mic stays responsive for Stop/Allow/Deny.
        if rt.control.paused:
            rt.control.resume()
            hud.set_paused(False)
        _submit_async(text, "voice")

    def _on_mic() -> None:
        hud = hud_ref[0]
        v = voice_ref[0]
        if hud is None:
            return
        if persistent_ws_ref[0] is not None and persistent_ws_ref[0].is_connected:
            live_ws_mic_on[0] = not live_ws_mic_on[0]
            persistent_ws_ref[0].set_mic_enabled(live_ws_mic_on[0])
            hud.set_listening(live_ws_mic_on[0])
            hud.set_notice(
                "Live WS mic ON (direct audio — zero Whisper lag)." if live_ws_mic_on[0] else "Live WS mic muted.",
                risk=False,
            )
            return
        if v is None or not v.status().stt_available:
            hud.set_notice("Local Offline Voice unavailable (check --text-only or audio deps).", risk=True)
            return
        if voice_listening[0]:
            v.stop_continuous_listen()
            voice_listening[0] = False
            hud.set_listening(False)
            hud.set_notice("Microphone paused.", risk=False)
        else:
            started = v.start_continuous_listen(
                on_transcript=_on_voice_transcript,
                on_error=lambda e: hud.set_notice(f"Voice error: {redact_sensitive_text(e)}", risk=True),
            )
            voice_listening[0] = bool(started)
            hud.set_listening(bool(started))
            hud.set_notice(
                "Listening via Local Offline Voice..." if started else "Could not start microphone.",
                risk=not started,
            )

    def _on_pause_toggle() -> None:
        rt = runtime_ref[0]
        hud = hud_ref[0]
        if rt is None or hud is None:
            return
        paused = rt.toggle_pause()
        if paused and persistent_ws_ref[0] is not None:
            persistent_ws_ref[0].interrupt()
            persistent_ws_ref[0].set_mic_enabled(False)
        elif not paused and persistent_ws_ref[0] is not None:
            persistent_ws_ref[0].set_mic_enabled(live_ws_mic_on[0])
        hud.set_paused(paused)
        hud.set_notice("Paused — click Resume to continue." if paused else "Resumed.", risk=False)

    def _on_stop() -> None:
        hud = hud_ref[0]
        rt = runtime_ref[0]
        if hud is not None:
            hud.resolve_pending_confirmation(False)
        if persistent_ws_ref[0] is not None:
            persistent_ws_ref[0].interrupt()
        if voice_ref[0] is not None:
            voice_ref[0].stop_speaking()
        if rt is not None:
            rt.trigger_barge_in("Stopped by user.")
        if hud is not None:
            hud.set_paused(False)
            hud.set_notice("Stopped. Esc to stop anytime.", risk=False)

    def _on_quit() -> None:
        stop_evt.set()
        _stop_persistent_ws()
        if voice_ref[0] is not None:
            voice_ref[0].stop_continuous_listen()
        if hud_ref[0] is not None:
            hud_ref[0].resolve_pending_confirmation(False)
            hud_ref[0].schedule_close(0)

    agy_prewarm_started = [False]

    def _ensure_agy_prewarm() -> None:
        if agy_prewarm_started[0]:
            return
        agy_prewarm_started[0] = True
        hud = hud_ref[0]
        threading.Thread(
            target=lambda: agy_bridge.prewarm(on_status=hud.set_agy_status if hud is not None else None),
            daemon=True,
        ).start()

    def _on_brain_mode_cycle() -> str:
        rt = runtime_ref[0]
        hud = hud_ref[0]
        order = ("antigravity", "hybrid", "local")
        cur = rt.brain_mode if rt is not None else args.brain
        nxt = order[(order.index(cur) + 1) % len(order)] if cur in order else "antigravity"
        if rt is not None:
            if rt.live_transport != "local":
                _stop_persistent_ws()
                rt.set_live_transport("local", live_audio=False)
                if hud is not None:
                    hud.set_live_transport("local")
            rt.set_brain_mode(nxt)
        if nxt in {"hybrid", "antigravity"}:
            _ensure_agy_prewarm()
        if hud is not None:
            hud.set_notice(f"Brain mode: {nxt} (Transport: Local).", risk=False)
        return nxt

    def _on_voice_to_agy_toggle() -> bool:
        rt = runtime_ref[0]
        hud = hud_ref[0]
        nxt = not rt.voice_to_agy if rt is not None else (not args.voice_to_agy)
        if rt is not None:
            rt.set_voice_to_agy(nxt)
            if nxt:
                if rt.live_transport != "local":
                    _stop_persistent_ws()
                    rt.set_live_transport("local", live_audio=False)
                    if hud is not None:
                        hud.set_live_transport("local")
                if rt.brain_mode == "local":
                    rt.set_brain_mode("antigravity")
                    if hud is not None:
                        hud.set_brain_mode("antigravity")
                _ensure_agy_prewarm()
        if hud is not None:
            hud.set_notice(
                "Direct AGY Voice ON (routing straight to Antigravity Cloud)." if nxt else "Direct AGY Voice OFF.",
                risk=False,
            )
        return nxt

    def _on_live_transport_cycle() -> str:
        from skydive_agy.adapters.gemini_live_webrtc import GeminiLiveWebRTCAdapter
        from skydive_agy.adapters.gemini_live_ws import GeminiLiveWebSocketAdapter

        rt = runtime_ref[0]
        hud = hud_ref[0]
        order = ("local", "ws", "webrtc")
        cur = rt.live_transport if rt is not None else args.live_transport
        nxt = order[(order.index(cur) + 1) % len(order)] if cur in order else "local"
        if rt is None:
            return nxt
        if nxt == "local":
            _stop_persistent_ws()
            rt.set_live_transport("local", live_audio=False)
            if args.prewarm_agy and rt.brain_mode in {"hybrid", "antigravity"}:
                _ensure_agy_prewarm()
            if hud is not None:
                hud.set_notice(f"Local transport selected. Brain mode is {rt.brain_mode}.", risk=False)
        elif nxt == "ws":
            rt.set_live_transport("ws", live_model="gemini-live-1", live_audio=True)
            health = GeminiLiveWebSocketAdapter(rt.config).health_check()
            if hud is not None:
                if health.ready:
                    threading.Thread(target=_start_persistent_ws, daemon=True).start()
                    hud.set_notice("Connecting persistent Live WS (zero Whisper lag)...", risk=False)
                else:
                    hud.set_notice(health.details, risk=True)
        else:
            _stop_persistent_ws()
            rt.set_live_transport("webrtc", live_model="gemini-live-duplex-1", live_audio=True)
            health = GeminiLiveWebRTCAdapter(rt.config).health_check()
            if hud is not None:
                if health.ready:
                    hud.set_notice("Transport: Live Duplex WebRTC (gemini-live-duplex-1).", risk=False)
                else:
                    hud.set_notice(f"{health.details} {health.action_required}".strip(), risk=True)
        return nxt

    agy_mode_tag = "Single-AGY" if single_model else "Dual-AGY"
    mode_tag = "DRY-RUN" if args.dry_run else "LIVE"
    hud = FloatingHUD(
        on_submit=_on_submit,
        on_mic=_on_mic,
        on_pause_toggle=_on_pause_toggle,
        on_stop=_on_stop,
        voice_label=DEFAULT_VOICE_LABEL,
        mode_summary=f"[{mode_tag}] {agy_mode_tag}",
        on_quit=_on_quit,
        on_brain_mode_cycle=_on_brain_mode_cycle,
        brain_mode=args.brain,
        on_voice_to_agy_toggle=_on_voice_to_agy_toggle,
        voice_to_agy=args.voice_to_agy,
        initial_agy_status="AGY Warming..." if (args.prewarm_agy and args.live_transport == "local") else "AGY Idle",
        live_transport=args.live_transport,
        on_live_transport_cycle=_on_live_transport_cycle,
    )
    hud_ref[0] = hud
    overlay_proxy = hud.create_overlay_proxy()

    def _confirm_callback(action: DesktopAction, assessment: SafetyAssessment) -> bool:
        return hud.request_confirmation(_format_action_summary(action), assessment.reason)

    runtime = LocalGpuRealtimeRuntime(
        config=config,
        dry_run=args.dry_run,
        overlay=not args.no_overlay,
        use_som=not args.no_som,
        all_screens=args.all_screens,
        crop_active_window=args.crop_window,
        auto_crop_window=not args.full_monitor,
        max_vlm_width=args.max_width,
        brain_mode=args.brain,
        agy_bridge=agy_bridge,
        use_local_caption_for_agy=not args.no_local_caption,
        agy_vision_fallback=args.agy_vision_fallback,
        max_agy_steps=args.max_steps,
        confirm_callback=_confirm_callback,
        overlay_proxy=overlay_proxy,
        external_window_provider=hud.get_last_external_window,
        voice_to_agy=args.voice_to_agy,
        on_stop_speaking=lambda: voice_ref[0].stop_speaking() if voice_ref[0] is not None else None,
        on_cancel_confirmation=lambda: hud.resolve_pending_confirmation(False),
        live_transport=args.live_transport,
        live_audio=args.live_audio,
        live_fps=config.live_fps,
        on_privacy_notice=lambda msg: hud.set_notice(msg, risk=True),
        allow_fast_reflexes_in_agy=args.fast_reflexes,
    )
    runtime_ref[0] = runtime

    try:
        if args.stream_fps > 0:
            runtime.start_stream(fps=args.stream_fps)

        if args.live_transport == "ws":
            threading.Thread(target=_start_persistent_ws, daemon=True).start()
        elif args.prewarm_agy and args.live_transport == "local":
            _ensure_agy_prewarm()

        if not args.text_only and args.live_transport != "ws":
            voice = FasterWhisperVoiceEngine(
                model_size=args.whisper_model,
                language=args.language,
                speech_threshold=args.speech_threshold,
                enable_tts=args.enable_tts,
                language_allowlist=allowlist,
                voice_task=args.voice_task,
                on_audio_level=hud.set_audio_level,
                on_status=lambda msg: hud.set_notice(msg, risk=False),
            )
            voice_ref[0] = voice
            if voice.status().stt_available:
                started = voice.start_continuous_listen(
                    on_transcript=_on_voice_transcript,
                    on_error=lambda e: hud.set_notice(f"Voice error: {redact_sensitive_text(e)}", risk=True),
                )
                voice_listening[0] = bool(started)
                hud.set_listening(bool(started))

        if not hud.maybe_show_cloud_privacy_banner(args.live_transport):
            hud.set_notice(
                f"Ready [{mode_tag}] — Click bar or Ctrl+Alt+Space to type | {DEFAULT_VOICE_LABEL}",
                risk=False,
            )
        hud.run()
    finally:
        stop_evt.set()
        _stop_persistent_ws()
        if voice_ref[0] is not None:
            voice_ref[0].stop_continuous_listen()
        runtime.stop("Shutting down.")
        runtime.close()
        hud.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not math.isfinite(args.speech_threshold) or args.speech_threshold <= 0.0:
        print(f"Error: --speech-threshold must be a positive finite number, got {args.speech_threshold!r}", file=sys.stderr)
        return 2
    if not math.isfinite(args.live_fps) or args.live_fps <= 0.0:
        print(f"Error: --live-fps must be a positive finite number, got {args.live_fps!r}", file=sys.stderr)
        return 2
    effective_live_fps = min(1.0, float(args.live_fps))
    allowlist = _parse_language_allowlist(args.language_allowlist)
    single_model = not args.agy_dual_model

    config = AssistantConfig(
        adapter="local-vlm",
        transport="stream-json",
        model=args.agy_model,
        live_ws_model=args.live_model,
        live_transport=args.live_transport,
        live_audio=args.live_audio,
        live_fps=effective_live_fps,
        orchestrator_model=args.agy_orchestrator_model,
        executor_model=args.agy_executor_model,
        local_vlm_url=args.url,
        local_vlm_model=args.model,
        local_vlm_api=args.api,
        dry_run=args.dry_run,
    )
    if args.check:
        return run_check(
            config,
            args.whisper_model,
            args.language,
            args.speech_threshold,
            brain_mode=args.brain,
            single_model=single_model,
            language_allowlist=allowlist,
            voice_task=args.voice_task,
        )

    if args.hud and args.once is None and not args.benchmark_stream:
        return _run_hud(args, config, allowlist)

    agy_bridge = (
        HybridAntigravityBridge(config, single_model=single_model)
        if args.brain in {"hybrid", "antigravity"}
        else None
    )
    runtime = LocalGpuRealtimeRuntime(
        config=config,
        dry_run=args.dry_run,
        overlay=not args.no_overlay,
        use_som=not args.no_som,
        all_screens=args.all_screens,
        crop_active_window=args.crop_window,
        auto_crop_window=not args.full_monitor,
        max_vlm_width=args.max_width,
        brain_mode=args.brain,
        agy_bridge=agy_bridge,
        use_local_caption_for_agy=not args.no_local_caption,
        agy_vision_fallback=args.agy_vision_fallback,
        max_agy_steps=args.max_steps,
        voice_to_agy=args.voice_to_agy,
        live_transport=args.live_transport,
        live_audio=args.live_audio,
        live_fps=effective_live_fps,
        on_privacy_notice=lambda msg: print(f"[Privacy Warning] {msg}", file=sys.stderr),
        allow_fast_reflexes_in_agy=args.fast_reflexes,
    )
    voice: FasterWhisperVoiceEngine | None = None
    stop_evt = threading.Event()
    try:
        if args.prewarm_agy and agy_bridge is not None and args.once is None and not args.benchmark_stream:
            warmed = agy_bridge.prewarm()
            print(f"[Antigravity stream-json prewarm] {'ready' if warmed else 'skipped'}")

        if args.benchmark_stream:
            fps = args.stream_fps if args.stream_fps > 0 else 6.0
            runtime.start_stream(fps=fps)
            time.sleep(2.0)
            stats = runtime.frame_buffer.stream_stats()
            latest, age_ms = runtime.frame_buffer.get_latest(max_age_sec=2.0)
            payload = {
                **stats,
                "latest_size": [latest.image.width, latest.image.height] if latest else None,
                "latest_origin": [latest.origin_x, latest.origin_y] if latest else None,
                "latest_age_ms": age_ms,
                "disk_pngs_written": 0,
            }
            print(json.dumps(payload, ensure_ascii=False))
            return 0

        if args.once is not None:
            res = runtime.handle_command(args.once)
            print(json.dumps(res.to_dict(), ensure_ascii=False))
            return 0 if res.ok else 2

        if args.stream_fps > 0:
            runtime.start_stream(fps=args.stream_fps)

        if not args.text_only:
            voice = FasterWhisperVoiceEngine(
                model_size=args.whisper_model,
                language=args.language,
                speech_threshold=args.speech_threshold,
                enable_tts=args.enable_tts,
                language_allowlist=allowlist,
                voice_task=args.voice_task,
            )
            if voice.status().stt_available:
                print(f"[Voice ON] {voice.display_label} (say 'quit' or 'stop assistant' to exit).")

                def _on_heard(text: str) -> None:
                    print(f"\n[Heard] {text}")
                    if text.strip().lower().rstrip(".!?") in {"quit", "exit", "stop assistant"}:
                        stop_evt.set()
                        return
                    res = runtime.handle_command(text, source="voice")
                    print(json.dumps(res.to_dict(), ensure_ascii=False))
                    if args.enable_tts and voice is not None and res.spoken_response:
                        voice.speak_async(res.spoken_response)

                voice.start_continuous_listen(
                    on_transcript=_on_heard,
                    on_error=lambda e: print(f"[Voice Error] {e}"),
                )

        def _stdin_loop() -> None:
            while not stop_evt.is_set():
                try:
                    line = input("> ")
                except EOFError:
                    stop_evt.set()
                    return
                if line.strip().lower() in {"quit", "exit"}:
                    stop_evt.set()
                    return
                if not line.strip():
                    continue
                res = runtime.handle_command(line)
                print(json.dumps(res.to_dict(), ensure_ascii=False))

        print(
            f"Skydive-Local-GPU ready (brain={args.brain}, $0 local Tiers 0-2). "
            "Prefix 'agy ...' for Antigravity Tier 3 escalation ('quit' to exit):"
        )
        threading.Thread(target=_stdin_loop, daemon=True).start()
        while not stop_evt.is_set():
            stop_evt.wait(0.2)
    except KeyboardInterrupt:
        stop_evt.set()
        runtime.stop("Interrupted.")
    finally:
        runtime.stop("Shutting down.")
        if voice is not None:
            voice.stop_continuous_listen()
        runtime.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
