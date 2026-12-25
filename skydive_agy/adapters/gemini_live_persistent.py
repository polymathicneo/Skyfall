"""Persistent always-open full-duplex Gemini Live WebSocket session.

Inspired by open-source low-latency desktop agents:
- `walidboulanouar/freefall`: 3-tier screen change gate (byte-identical skip,
  96x60 thumbnail global diff, 4x4 local cell diff with blinking-caret ignore),
  direct 16 kHz PCM mic audio streaming (zero local Whisper lag),
  `contextWindowCompression` + `sessionResumption` handle rotation, 64-entry
  `call_id` deduplication, and 6-clock telemetry.
- `saadkamal/opensky`: single always-open `BidiGenerateContent` socket with
  `x-goog-api-key` header auth, `compression=None`, immediate fresh JPEG
  attached before `toolResponse` on the same socket, and instant barge-in.
- `ThinkFlowLab/openSkydive`: minimal-latency audio/frame gating and instant
  audio flush on interruption.

All desktop actions still execute through the caller's unified safety callback
(`LocalGpuRealtimeRuntime.execute_persistent_live_action`). No MCP, no new pip
installs, and no plaintext API keys stored on disk.
"""

from __future__ import annotations

import asyncio
import base64
import collections
import io
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from PIL import Image

from ..config import AssistantConfig
from ..safety import redact_sensitive_text
from .agy_cli import ModelUnavailableError
from .base import AdapterHealth
from .gemini_live_ws import (
    DEFAULT_LIVE_WS_MODEL,
    DESKTOP_SYSTEM_INSTRUCTION,
    GEMINI_LIVE_WS_URL,
    PCM_INPUT_SAMPLE_RATE,
    PCM_OUTPUT_SAMPLE_RATE,
    LiveServerEvent,
    PcmAudioOutputPlayer,
    _is_audio_only_live_model,
    _is_model_unavailable_text,
    _is_transient_disconnect,
    _normalize_modalities,
    _safe_close_ws,
    build_desktop_tool_declarations,
    clamp_live_fps,
    encode_tool_response_message,
    encode_user_text_message,
    float32_to_pcm16le,
    normalize_ws_model_name,
    parse_live_server_event,
)

THUMB_W = 96
THUMB_H = 60
CELL_SIZE = 4
MAX_CALL_ID_CACHE = 64
MIC_BLOCK_SAMPLES = int(PCM_INPUT_SAMPLE_RATE * 0.05)  # 50 ms chunks


def _grayscale_thumb(image: Image.Image) -> np.ndarray:
    gray = image.convert("L").resize((THUMB_W, THUMB_H), Image.Resampling.BILINEAR)
    return np.asarray(gray, dtype=np.float32)


class ScreenChangeGate:
    """Freefall-inspired 3-tier delta gate capping cloud video frames at `<= 1.0 FPS`."""

    def __init__(
        self,
        *,
        threshold: float = 1.5,
        local_multiplier: float = 4.0,
        active_interval_sec: float = 1.0,
        idle_interval_sec: float = 3.0,
        heartbeat_sec: float = 15.0,
        max_fps: float = 1.0,
    ) -> None:
        self.threshold = float(threshold)
        self.local_multiplier = float(local_multiplier)
        self.min_interval_sec = max(1.0, 1.0 / clamp_live_fps(max_fps))
        self.active_interval_sec = max(self.min_interval_sec, float(active_interval_sec))
        self.idle_interval_sec = max(self.active_interval_sec, float(idle_interval_sec))
        self.heartbeat_sec = max(self.idle_interval_sec, float(heartbeat_sec))
        self._last_thumb: np.ndarray | None = None
        self._last_bytes: bytes | None = None
        self._last_sent_at: float | None = None

    def mark_sent(self, image: Image.Image, *, now: float | None = None) -> None:
        thumb = _grayscale_thumb(image)
        self._last_thumb = thumb
        self._last_bytes = thumb.astype(np.uint8).tobytes()
        self._last_sent_at = time.monotonic() if now is None else float(now)

    def should_send(
        self,
        image: Image.Image,
        *,
        now: float | None = None,
        active: bool = False,
        force: bool = False,
    ) -> tuple[bool, float]:
        ts = time.monotonic() if now is None else float(now)
        if self._last_sent_at is None or self._last_thumb is None or self._last_bytes is None:
            self.mark_sent(image, now=ts)
            return True, 100.0

        elapsed = ts - self._last_sent_at
        if not force and elapsed < self.min_interval_sec:
            return False, 0.0

        thumb = _grayscale_thumb(image)
        raw_bytes = thumb.astype(np.uint8).tobytes()

        if force:
            diff_val = float(np.mean(np.abs(thumb - self._last_thumb)))
            self._last_thumb = thumb
            self._last_bytes = raw_bytes
            self._last_sent_at = ts
            return True, diff_val

        if elapsed >= self.heartbeat_sec:
            diff_val = float(np.mean(np.abs(thumb - self._last_thumb)))
            self._last_thumb = thumb
            self._last_bytes = raw_bytes
            self._last_sent_at = ts
            return True, diff_val

        min_gap = self.active_interval_sec if active else self.idle_interval_sec
        if elapsed < min_gap:
            return False, 0.0

        # Tier 1: byte-identical thumbnail skip
        if raw_bytes == self._last_bytes:
            return False, 0.0

        abs_diff = np.abs(thumb - self._last_thumb)
        global_diff = float(np.mean(abs_diff))

        # Tier 2: broad frame change
        changed = global_diff >= self.threshold

        # Tier 3: local 4x4 cell change (catches typing/checkboxes) minus blinking caret
        if not changed:
            local_thresh = self.threshold * self.local_multiplier
            grid = abs_diff.reshape(THUMB_H // CELL_SIZE, CELL_SIZE, THUMB_W // CELL_SIZE, CELL_SIZE)
            cell_means = grid.mean(axis=(1, 3))
            if float(cell_means.max()) >= local_thresh:
                ys, xs = np.where(cell_means >= local_thresh)
                box_h = int(ys.max() - ys.min() + 1) if ys.size else 0
                box_w = int(xs.max() - xs.min() + 1) if xs.size else 0
                # Ignore tiny blinking text carets (<= 1x2 grid cells, very low global diff)
                is_caret = global_diff < 0.3 and box_w <= 1 and box_h <= 2
                if not is_caret:
                    changed = True

        if not changed:
            return False, global_diff

        self._last_thumb = thumb
        self._last_bytes = raw_bytes
        self._last_sent_at = ts
        return True, global_diff


def build_persistent_setup_message(
    model: str = DEFAULT_LIVE_WS_MODEL,
    *,
    system_instruction: str = DESKTOP_SYSTEM_INSTRUCTION,
    tool_declarations: list[dict[str, Any]] | None = None,
    response_modalities: tuple[str, ...] | list[str] | None = None,
    media_resolution: str = "MEDIA_RESOLUTION_LOW",
    silence_duration_ms: int = 300,
    resumption_handle: str = "",
    enable_compression: bool = True,
    enable_vad: bool = True,
) -> dict[str, Any]:
    """Build low-latency persistent `BidiGenerateContent` setup payload."""
    norm_model = normalize_ws_model_name(model)
    if response_modalities is None:
        modalities = ["AUDIO"] if _is_audio_only_live_model(norm_model) else ["TEXT"]
    else:
        modalities = _normalize_modalities(response_modalities)
    decls = tool_declarations if tool_declarations is not None else build_desktop_tool_declarations()
    gen_cfg: dict[str, Any] = {"responseModalities": modalities}
    if media_resolution:
        gen_cfg["mediaResolution"] = str(media_resolution)

    setup_obj: dict[str, Any] = {
        "model": norm_model,
        "generationConfig": gen_cfg,
        "systemInstruction": {"parts": [{"text": system_instruction}]},
        "tools": [{"functionDeclarations": decls}],
    }
    if "AUDIO" in modalities:
        setup_obj["inputAudioTranscription"] = {}
        setup_obj["outputAudioTranscription"] = {}
    if enable_compression:
        setup_obj["contextWindowCompression"] = {"slidingWindow": {}}
    setup_obj["sessionResumption"] = {"handle": resumption_handle} if resumption_handle else {}
    if enable_vad:
        setup_obj["realtimeInputConfig"] = {
            "activityHandling": "START_OF_ACTIVITY_INTERRUPTS",
            "automaticActivityDetection": {
                "silenceDurationMs": max(100, int(silence_duration_ms)),
            },
        }
    return {"setup": setup_obj}


def encode_realtime_audio(
    pcm16_bytes: bytes,
    sample_rate: int = PCM_INPUT_SAMPLE_RATE,
) -> dict[str, Any]:
    """Encode 16 kHz PCM16LE mic audio using `realtimeInput.audio`."""
    if not isinstance(pcm16_bytes, (bytes, bytearray)):
        raise ValueError("pcm16_bytes must be bytes or bytearray.")
    if len(pcm16_bytes) % 2 != 0:
        raise ValueError("pcm16_bytes length must be even (16-bit PCM little-endian).")
    return {
        "realtimeInput": {
            "audio": {
                "mimeType": f"audio/pcm;rate={int(sample_rate)}",
                "data": base64.b64encode(bytes(pcm16_bytes)).decode("ascii"),
            }
        }
    }


def encode_realtime_video(
    image: Image.Image,
    max_width: int = 1280,
    quality: int = 70,
) -> dict[str, Any]:
    """Encode a JPEG screen frame using `realtimeInput.video`."""
    rgb = image.convert("RGB")
    if max_width > 0 and rgb.width > max_width:
        ratio = max_width / float(rgb.width)
        rgb = rgb.resize((max_width, max(1, int(round(rgb.height * ratio)))), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=max(30, min(95, int(quality))), optimize=False)
    return {
        "realtimeInput": {
            "video": {
                "mimeType": "image/jpeg",
                "data": base64.b64encode(buf.getvalue()).decode("ascii"),
            }
        }
    }


@dataclass(frozen=True)
class PersistentServerEvent:
    base: LiveServerEvent
    input_transcription: str = ""
    resumption_handle: str = ""
    resumable: bool = False
    cancelled_call_ids: tuple[str, ...] = ()


def parse_persistent_server_event(raw_json: str) -> PersistentServerEvent:
    """Parse `BidiGenerateContent` events including resumption & input transcripts."""
    import json

    base = parse_live_server_event(raw_json)
    data = json.loads(raw_json)
    if not isinstance(data, dict):
        return PersistentServerEvent(base=base)

    input_tr = ""
    sc = data.get("serverContent")
    if isinstance(sc, dict):
        in_obj = sc.get("inputTranscription")
        if isinstance(in_obj, dict) and isinstance(in_obj.get("text"), str):
            input_tr = in_obj["text"]

    resumption_handle = ""
    resumable = False
    sr = data.get("sessionResumptionUpdate")
    if isinstance(sr, dict):
        resumable = bool(sr.get("resumable"))
        if isinstance(sr.get("newHandle"), str) and sr["newHandle"]:
            resumption_handle = sr["newHandle"]

    cancelled: list[str] = []
    tcc = data.get("toolCallCancellation")
    if isinstance(tcc, dict):
        for cid in tcc.get("ids") or []:
            if cid is not None:
                cancelled.append(str(cid))

    return PersistentServerEvent(
        base=base,
        input_transcription=input_tr,
        resumption_handle=resumption_handle,
        resumable=resumable,
        cancelled_call_ids=tuple(cancelled),
    )


@dataclass(frozen=True)
class PersistentLiveStats:
    connected: bool = False
    connect_ms: int = 0
    last_first_response_ms: int = 0
    last_tool_exec_ms: int = 0
    frames_sent: int = 0
    audio_chunks_sent: int = 0
    audio_chunks_recv: int = 0
    reconnects: int = 0
    resumption_handle_active: bool = False
    connect_count: int = 0


class PersistentGeminiLiveSession:
    """Always-open bidirectional Gemini Live WebSocket session with zero Whisper lag."""

    def __init__(
        self,
        config: AssistantConfig,
        *,
        execute_action: Callable[[Any], tuple[bool, str]] | None = None,
        frame_buffer: Any | None = None,
        api_key: str | None = None,
        enable_mic: bool = True,
        play_audio: bool = True,
        silence_duration_ms: int = 300,
        media_resolution: str = "MEDIA_RESOLUTION_LOW",
        on_user_transcript: Callable[[str], None] | None = None,
        on_agent_text: Callable[[str], None] | None = None,
        on_audio: Callable[[bytes, int], None] | None = None,
        on_audio_level: Callable[[float], None] | None = None,
        on_interrupted: Callable[[], None] | None = None,
        on_status: Callable[[str], None] | None = None,
        on_error: Callable[[str], None] | None = None,
        ws_connect: Callable[..., Any] | None = None,
        audio_player: Any | None = None,
        max_reconnects: int = 3,
        max_video_width: int = 1280,
        jpeg_quality: int = 70,
    ) -> None:
        self.config = config
        self._api_key = os.environ.get("GEMINI_API_KEY", "").strip() if api_key is None else api_key.strip()
        raw_model = getattr(config, "live_ws_model", DEFAULT_LIVE_WS_MODEL) or DEFAULT_LIVE_WS_MODEL
        self.live_model = normalize_ws_model_name(raw_model)
        self.live_fps = clamp_live_fps(getattr(config, "live_fps", 1.0))
        self.response_modalities: tuple[str, ...] = (
            ("AUDIO",) if _is_audio_only_live_model(self.live_model) else ("TEXT",)
        )
        self.media_resolution = media_resolution
        self.silence_duration_ms = int(silence_duration_ms)
        self.max_reconnects = max(0, int(max_reconnects))
        self.max_video_width = int(max_video_width)
        self.jpeg_quality = int(jpeg_quality)

        self._execute_action = execute_action or (lambda _a: (True, "ok"))
        self._frame_buffer = frame_buffer
        self._ws_connect = ws_connect
        self._enable_mic = bool(enable_mic)
        self._play_audio = bool(play_audio)
        self._audio_player = audio_player if audio_player is not None else (
            PcmAudioOutputPlayer(sample_rate=PCM_OUTPUT_SAMPLE_RATE) if play_audio else None
        )

        self.on_user_transcript = on_user_transcript
        self.on_agent_text = on_agent_text
        self.on_audio = on_audio
        self.on_audio_level = on_audio_level
        self.on_interrupted = on_interrupted
        self.on_status = on_status
        self.on_error = on_error

        self.gate = ScreenChangeGate(max_fps=self.live_fps)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._stop_flag = threading.Event()
        self._ready_evt = threading.Event()
        self._send_queue: asyncio.Queue[dict[str, Any]] | None = None
        self._audio_out_q: asyncio.Queue[bytes] | None = None
        self._ws: Any | None = None

        self._lock = threading.Lock()
        self._connected = False
        self._connect_ms = 0
        self._connect_count = 0
        self._reconnects = 0
        self._frames_sent = 0
        self._audio_chunks_sent = 0
        self._audio_chunks_recv = 0
        self._last_first_response_ms = 0
        self._last_tool_exec_ms = 0
        self._turn_sent_at: float | None = None
        self._last_active_at = 0.0
        self._resumption_handle = ""
        self._abort_gen = 0
        self._startup_error = ""
        self._answered_calls: collections.OrderedDict[str, dict[str, Any]] = collections.OrderedDict()
        self._cancelled_ids: set[str] = set()
        self._agent_turn_buf: list[str] = []

    def health_check(self) -> AdapterHealth:
        if not self._api_key:
            return AdapterHealth(
                name="gemini-live-persistent",
                ready=False,
                authenticated=False,
                uses_existing_agy_quota=False,
                details="GEMINI_API_KEY is not set in Windows environment.",
                action_required="Set GEMINI_API_KEY via `setx GEMINI_API_KEY \"...\"` and reopen.",
            )
        return AdapterHealth(
            name="gemini-live-persistent",
            ready=True,
            authenticated=True,
            uses_existing_agy_quota=False,
            details=f"Persistent full-duplex Live WS ready for {self.live_model} (zero local Whisper lag).",
        )

    def _redact(self, text: str) -> str:
        safe = redact_sensitive_text(str(text))
        if self._api_key:
            safe = safe.replace(self._api_key, "<REDACTED>")
        return safe

    def _emit(self, cb: Callable[..., None] | None, *args: Any) -> None:
        if cb is not None:
            try:
                cb(*args)
            except Exception:
                pass

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive() and not self._stop_flag.is_set()

    @property
    def is_connected(self) -> bool:
        with self._lock:
            return self._connected

    def stats(self) -> PersistentLiveStats:
        with self._lock:
            return PersistentLiveStats(
                connected=self._connected,
                connect_ms=self._connect_ms,
                last_first_response_ms=self._last_first_response_ms,
                last_tool_exec_ms=self._last_tool_exec_ms,
                frames_sent=self._frames_sent,
                audio_chunks_sent=self._audio_chunks_sent,
                audio_chunks_recv=self._audio_chunks_recv,
                reconnects=self._reconnects,
                resumption_handle_active=bool(self._resumption_handle),
                connect_count=self._connect_count,
            )

    @property
    def startup_error(self) -> str:
        with self._lock:
            return self._startup_error

    def set_mic_enabled(self, enabled: bool) -> None:
        with self._lock:
            self._enable_mic = bool(enabled)

    def interrupt(self) -> None:
        with self._lock:
            self._abort_gen += 1
        if self._audio_player is not None:
            try:
                self._audio_player.stop()
            except Exception:
                pass
        self._emit(self.on_interrupted)

    def _record_answered(self, call_id: str, payload: dict[str, Any]) -> None:
        if not call_id:
            return
        with self._lock:
            self._answered_calls[call_id] = payload
            self._answered_calls.move_to_end(call_id)
            while len(self._answered_calls) > MAX_CALL_ID_CACHE:
                self._answered_calls.popitem(last=False)

    def _lookup_answered(self, call_id: str) -> dict[str, Any] | None:
        if not call_id:
            return None
        with self._lock:
            return self._answered_calls.get(call_id)

    def _grab_frame(self, *, force: bool = False) -> Image.Image | None:
        fb = self._frame_buffer
        if fb is None:
            return None
        try:
            if not force and hasattr(fb, "get_latest"):
                latest, _age = fb.get_latest(max_age_sec=1.5)
                if latest is not None and getattr(latest, "image", None) is not None:
                    return latest.image
            if hasattr(fb, "capture"):
                img_opt, *_ = fb.capture(force=force)
                return img_opt
        except Exception:
            return None
        return None

    def send_text(self, text: str, *, include_frame: bool = True) -> bool:
        cleaned = (text or "").strip()
        if not cleaned or not self.is_running or self._loop is None:
            return False
        with self._lock:
            self._turn_sent_at = time.monotonic()
            self._last_active_at = self._turn_sent_at

        def _enqueue() -> None:
            q = self._send_queue
            if q is None:
                return
            if include_frame:
                img = self._grab_frame(force=True)
                if img is not None:
                    self.gate.mark_sent(img)
                    q.put_nowait(encode_realtime_video(img, max_width=self.max_video_width, quality=self.jpeg_quality))
                    with self._lock:
                        self._frames_sent += 1
            q.put_nowait(encode_user_text_message(cleaned))

        try:
            self._loop.call_soon_threadsafe(_enqueue)
            return True
        except RuntimeError:
            return False

    def start(self, *, wait_sec: float = 5.0) -> bool:
        if self.is_running:
            return self.is_connected
        if not self._api_key:
            msg = "GEMINI_API_KEY is not set in Windows environment."
            with self._lock:
                self._startup_error = msg
            self._emit(self.on_error, msg)
            return False
        self._stop_flag.clear()
        self._ready_evt.clear()
        with self._lock:
            self._startup_error = ""
        self._thread = threading.Thread(target=self._run_thread, daemon=True, name="SkydivePersistentLiveWS")
        self._thread.start()
        if wait_sec > 0:
            self._ready_evt.wait(timeout=wait_sec)
        return self.is_connected

    def stop(self, timeout_sec: float = 3.0) -> None:
        self._stop_flag.set()
        self.interrupt()
        loop = self._loop
        if loop is not None and not loop.is_closed():
            ws = self._ws
            if ws is not None:
                try:
                    asyncio.run_coroutine_threadsafe(_safe_close_ws(ws), loop)
                except Exception:
                    pass
        t = self._thread
        self._thread = None
        if t is not None and t is not threading.current_thread():
            t.join(timeout=timeout_sec)
        with self._lock:
            self._connected = False

    def _run_thread(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        try:
            loop.run_until_complete(self._session_supervisor())
        except Exception as exc:
            safe = self._redact(str(exc))
            with self._lock:
                self._startup_error = safe
            self._emit(self.on_error, safe)
        finally:
            self._ready_evt.set()
            try:
                pending = asyncio.all_tasks(loop)
                for task in pending:
                    task.cancel()
                if pending:
                    loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            except Exception:
                pass
            loop.close()
            self._loop = None

    async def _open_socket(self) -> Any:
        headers = {"x-goog-api-key": self._api_key}
        if self._ws_connect is not None:
            conn = self._ws_connect(GEMINI_LIVE_WS_URL, headers)
            if hasattr(conn, "__aenter__"):
                return await conn.__aenter__()
            return await conn
        import websockets

        return await websockets.connect(
            GEMINI_LIVE_WS_URL,
            additional_headers=headers,
            compression=None,
            max_size=None,
        )

    async def _session_supervisor(self) -> None:
        import json

        reconnect_attempts = 0
        while not self._stop_flag.is_set():
            t_conn = time.perf_counter()
            ws = None
            try:
                ws = await self._open_socket()
                self._ws = ws
                with self._lock:
                    self._connect_count += 1
                    handle = self._resumption_handle
                setup = build_persistent_setup_message(
                    model=self.live_model,
                    response_modalities=self.response_modalities,
                    media_resolution=self.media_resolution,
                    silence_duration_ms=self.silence_duration_ms,
                    resumption_handle=handle,
                )
                await ws.send(json.dumps(setup))
                raw_setup = await asyncio.wait_for(ws.recv(), timeout=15.0)
                ev = parse_persistent_server_event(
                    raw_setup if isinstance(raw_setup, str) else raw_setup.decode("utf-8")
                )
                if ev.base.error:
                    if ev.base.model_unavailable or _is_model_unavailable_text(ev.base.error):
                        raise ModelUnavailableError(
                            f"Requested Gemini Live model '{self.live_model}' is unavailable. Details: {ev.base.error}"
                        )
                    raise RuntimeError(f"Gemini Live setup error: {self._redact(ev.base.error)}")
                if ev.resumption_handle:
                    with self._lock:
                        self._resumption_handle = ev.resumption_handle

                connect_ms = int(round((time.perf_counter() - t_conn) * 1000))
                with self._lock:
                    self._connected = True
                    self._connect_ms = connect_ms
                self._ready_evt.set()
                self._emit(self.on_status, f"Live WS connected ({connect_ms} ms) — speak directly or type.")

                self._send_queue = asyncio.Queue(maxsize=256)
                # Push initial frame immediately so first turn sees the desktop.
                init_img = self._grab_frame(force=True)
                if init_img is not None:
                    self.gate.mark_sent(init_img)
                    await ws.send(
                        json.dumps(
                            encode_realtime_video(
                                init_img,
                                max_width=self.max_video_width,
                                quality=self.jpeg_quality,
                            )
                        )
                    )
                    with self._lock:
                        self._frames_sent += 1

                reconnect_attempts = 0
                should_rotate = await self._run_connected_tasks(ws)
                with self._lock:
                    self._connected = False
                if not should_rotate or self._stop_flag.is_set():
                    break
                with self._lock:
                    self._reconnects += 1
                self._emit(self.on_status, "Live WS rotating session...")
            except ModelUnavailableError as exc:
                safe = self._redact(str(exc))
                with self._lock:
                    self._connected = False
                    self._startup_error = safe
                self._ready_evt.set()
                self._emit(self.on_error, safe)
                break
            except Exception as exc:
                safe = self._redact(str(exc))
                with self._lock:
                    self._connected = False
                if (
                    not self._stop_flag.is_set()
                    and reconnect_attempts < self.max_reconnects
                    and _is_transient_disconnect(exc)
                ):
                    reconnect_attempts += 1
                    with self._lock:
                        self._reconnects += 1
                    self._emit(self.on_status, f"Live WS reconnecting ({reconnect_attempts}/{self.max_reconnects})...")
                    await asyncio.sleep(min(2.0, 0.3 * reconnect_attempts))
                    continue
                with self._lock:
                    self._startup_error = safe
                self._ready_evt.set()
                if not self._stop_flag.is_set():
                    self._emit(self.on_error, safe)
                break
            finally:
                if ws is not None:
                    await _safe_close_ws(ws)
                self._ws = None
        self._ready_evt.set()

    async def _run_connected_tasks(self, ws: Any) -> bool:
        import json

        rotate_evt = asyncio.Event()

        async def _writer() -> None:
            q = self._send_queue
            assert q is not None
            while not self._stop_flag.is_set() and not rotate_evt.is_set():
                try:
                    msg = await asyncio.wait_for(q.get(), timeout=0.2)
                except asyncio.TimeoutError:
                    continue
                await ws.send(json.dumps(msg))

        async def _frames() -> None:
            while not self._stop_flag.is_set() and not rotate_evt.is_set():
                await asyncio.sleep(0.5)
                if self._frame_buffer is None or self._send_queue is None:
                    continue
                img = self._grab_frame(force=False)
                if img is None:
                    continue
                with self._lock:
                    is_active = (time.monotonic() - self._last_active_at) < 4.0
                send_it, _diff = self.gate.should_send(img, active=is_active)
                if send_it and not self._send_queue.full():
                    self._send_queue.put_nowait(
                        encode_realtime_video(img, max_width=self.max_video_width, quality=self.jpeg_quality)
                    )
                    with self._lock:
                        self._frames_sent += 1

        async def _mic() -> None:
            if not self._enable_mic or self._ws_connect is not None:
                while not self._stop_flag.is_set() and not rotate_evt.is_set():
                    await asyncio.sleep(0.2)
                return
            try:
                import sounddevice as sd  # type: ignore[import-not-found]
            except Exception as exc:
                self._emit(self.on_error, f"Live WS mic unavailable: {self._redact(str(exc))}")
                return

            loop = asyncio.get_running_loop()

            def _cb(indata: Any, _frames_n: int, _time_info: Any, _status: Any) -> None:
                if self._stop_flag.is_set() or rotate_evt.is_set():
                    return
                with self._lock:
                    mic_on = self._enable_mic
                if not mic_on:
                    return
                mono = np.asarray(indata[:, 0], dtype=np.float32)
                rms = float(np.sqrt(np.mean(mono * mono))) if mono.size else 0.0
                if self.on_audio_level is not None:
                    try:
                        self.on_audio_level(rms)
                    except Exception:
                        pass
                if rms >= 0.008:
                    with self._lock:
                        self._last_active_at = time.monotonic()
                pcm = float32_to_pcm16le(mono)
                if pcm and self._send_queue is not None:
                    def _put() -> None:
                        if self._send_queue is not None and not self._send_queue.full():
                            self._send_queue.put_nowait(encode_realtime_audio(pcm))
                            with self._lock:
                                self._audio_chunks_sent += 1

                    try:
                        loop.call_soon_threadsafe(_put)
                    except RuntimeError:
                        pass

            try:
                with sd.InputStream(
                    samplerate=PCM_INPUT_SAMPLE_RATE,
                    channels=1,
                    dtype="float32",
                    blocksize=MIC_BLOCK_SAMPLES,
                    callback=_cb,
                ):
                    while not self._stop_flag.is_set() and not rotate_evt.is_set():
                        await asyncio.sleep(0.1)
            except Exception as exc:
                if not self._stop_flag.is_set():
                    self._emit(self.on_error, f"Live WS mic error: {self._redact(str(exc))}")

        async def _reader() -> None:
            while not self._stop_flag.is_set() and not rotate_evt.is_set():
                raw = await ws.recv()
                ev = parse_persistent_server_event(raw if isinstance(raw, str) else raw.decode("utf-8"))
                base = ev.base
                if ev.resumption_handle:
                    with self._lock:
                        self._resumption_handle = ev.resumption_handle
                if ev.cancelled_call_ids:
                    with self._lock:
                        self._cancelled_ids.update(ev.cancelled_call_ids)
                if base.error:
                    if base.model_unavailable or _is_model_unavailable_text(base.error):
                        raise ModelUnavailableError(
                            f"Requested Gemini Live model '{self.live_model}' is unavailable. Details: {base.error}"
                        )
                    raise RuntimeError(f"Gemini Live error: {self._redact(base.error)}")
                if base.go_away:
                    rotate_evt.set()
                    return
                if ev.input_transcription:
                    with self._lock:
                        self._last_active_at = time.monotonic()
                    self._emit(self.on_user_transcript, ev.input_transcription)
                if base.interrupted:
                    self._agent_turn_buf.clear()
                    if self._audio_player is not None:
                        try:
                            self._audio_player.stop()
                        except Exception:
                            pass
                    self._emit(self.on_interrupted)
                for delta in base.text_deltas:
                    self._record_first_response()
                    self._agent_turn_buf.append(delta)
                    self._emit(self.on_agent_text, "".join(self._agent_turn_buf).strip())
                for chunk in base.audio_chunks:
                    self._record_first_response()
                    with self._lock:
                        self._audio_chunks_recv += 1
                    if self._audio_player is not None:
                        try:
                            self._audio_player.write(chunk)
                        except Exception:
                            pass
                    if self.on_audio is not None:
                        self._emit(self.on_audio, chunk, PCM_OUTPUT_SAMPLE_RATE)
                for call in base.tool_calls:
                    await self._handle_tool_call(call)
                if base.turn_complete:
                    self._agent_turn_buf.clear()
                    with self._lock:
                        self._turn_sent_at = None

        tasks = [
            asyncio.create_task(_writer()),
            asyncio.create_task(_frames()),
            asyncio.create_task(_mic()),
            asyncio.create_task(_reader()),
        ]
        try:
            done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for p in pending:
                p.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            for d in done:
                exc = d.exception()
                if exc is not None:
                    raise exc
        finally:
            for t in tasks:
                if not t.done():
                    t.cancel()
        return rotate_evt.is_set()

    def _record_first_response(self) -> None:
        with self._lock:
            if self._turn_sent_at is not None:
                ms = int(round((time.monotonic() - self._turn_sent_at) * 1000))
                self._last_first_response_ms = ms
                self._turn_sent_at = None

    async def _handle_tool_call(self, call: Any) -> None:
        q = self._send_queue
        if q is None:
            return
        with self._lock:
            if call.call_id and call.call_id in self._cancelled_ids:
                return
            cached = self._answered_calls.get(call.call_id) if call.call_id else None
            gen_start = self._abort_gen

        if cached is not None:
            await q.put(encode_tool_response_message(call.call_id, call.name, cached))
            return

        t_tool = time.perf_counter()
        try:
            ok, note = await asyncio.to_thread(self._execute_action, call.action)
        except Exception as exc:
            ok, note = False, self._redact(str(exc))
        exec_ms = int(round((time.perf_counter() - t_tool) * 1000))
        with self._lock:
            self._last_tool_exec_ms = exec_ms
            self._last_active_at = time.monotonic()
            aborted = self._abort_gen != gen_start

        result_payload = {"ok": bool(ok), "detail": self._redact(note), "exec_ms": exec_ms}
        self._record_answered(call.call_id, result_payload)

        if not aborted and self._frame_buffer is not None:
            fresh_img = self._grab_frame(force=True)
            if fresh_img is not None:
                self.gate.mark_sent(fresh_img)
                await q.put(
                    encode_realtime_video(
                        fresh_img,
                        max_width=self.max_video_width,
                        quality=self.jpeg_quality,
                    )
                )
                with self._lock:
                    self._frames_sent += 1

        await q.put(encode_tool_response_message(call.call_id, call.name, result_payload))
