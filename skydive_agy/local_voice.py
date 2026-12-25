"""Offline Faster-Whisper + sounddevice VAD voice engine (100% local, zero cloud billing).

NOTE:
Explicitly separate from native Antigravity Voice Mode (`is_native_antigravity_voice = False`).
Runs cleanly inside `.venv-gpu` (Python 3.14), and degrades gracefully with a clear message
if imported under an interpreter without `faster-whisper`/`sounddevice`.
"""

from __future__ import annotations

import collections
import math
import os
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Protocol, runtime_checkable

import numpy as np

from .voice import VoiceEngine, VoiceStatus, WindowsSpeechFallbackEngine

SAMPLE_RATE = 16000
BLOCK_SAMPLES = 1600  # 100 ms blocks

SUPPORTED_WHISPER_MODELS: tuple[str, ...] = ("large-v3-turbo", "small", "base", "tiny")
PREAPPROVED_WHISPER_MODELS: frozenset[str] = frozenset({"large-v3-turbo"})
DESKTOP_VOICE_INITIAL_PROMPT = (
    "Nepali and English desktop commands: open calculator, scroll down, click, type, "
    "calc khola, word khola, tala scroll gara, mathi scroll gara, likha, hunchha, nagara."
)


@runtime_checkable
class VadBackend(Protocol):
    def is_speech(self, samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bool: ...


@runtime_checkable
class TtsBackend(Protocol):
    def speak_async(self, text: str) -> None: ...
    def stop_speaking(self) -> None: ...
    def status(self) -> VoiceStatus: ...


class RmsVadBackend:
    """Lightweight numpy RMS voice-activity detector (zero external pip dependencies)."""

    def __init__(self, threshold: float = 0.005) -> None:
        thresh = float(threshold)
        if not math.isfinite(thresh) or thresh <= 0.0:
            raise ValueError(f"threshold must be a positive finite number, got {threshold!r}")
        self.threshold = thresh

    def is_speech(self, samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bool:
        return detect_speech_segments(samples, sample_rate=sample_rate, threshold=self.threshold)


def is_whisper_model_cached(model_size: str) -> bool:
    """Return True if `model_size` resolves to an existing local dir or local HF cache."""
    raw = (model_size or "").strip()
    if not raw:
        return False
    local_dir = Path(raw)
    if local_dir.is_dir():
        return True
    try:
        from faster_whisper.utils import download_model  # type: ignore[import-not-found]

        resolved = download_model(raw, local_files_only=True)
        return bool(resolved)
    except Exception:
        return False


def ensure_whisper_model_downloaded(
    model_size: str,
    *,
    auto_approved: bool = False,
    prompt_fn: Callable[[str], bool] | None = None,
) -> bool:
    """Guard uncached Whisper models with explicit approval (pre-approving large-v3-turbo)."""
    raw = (model_size or "").strip()
    if not raw:
        return False
    if is_whisper_model_cached(raw):
        return True
    if auto_approved or raw in PREAPPROVED_WHISPER_MODELS:
        return True
    msg = (
        f"Whisper model '{raw}' is not cached locally and may download weights from Hugging Face. "
        "Download now? [y/N]: "
    )
    if prompt_fn is not None:
        return bool(prompt_fn(msg))
    if sys.stdin is not None and sys.stdin.isatty():
        try:
            answer = input(msg).strip().lower()
            return answer in {"y", "yes"}
        except (EOFError, OSError):
            return False
    return False


def compute_rms(samples: np.ndarray) -> float:
    """Compute root-mean-square amplitude of a float32/int16 audio chunk."""
    if samples.size == 0:
        return 0.0
    arr = np.asarray(samples, dtype=np.float32)
    return float(np.sqrt(np.mean(arr * arr)))


def detect_speech_segments(
    samples: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    threshold: float = 0.005,
) -> bool:
    """Return True if any 100 ms frame in `samples` exceeds the RMS speech threshold."""
    if samples.size == 0:
        return False
    frame_len = max(1, int(sample_rate * 0.1))
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    for start in range(0, arr.size, frame_len):
        if compute_rms(arr[start : start + frame_len]) >= threshold:
            return True
    return False


class FasterWhisperVoiceEngine(VoiceEngine):
    """Local GPU/CPU Faster-Whisper STT with optional Windows SAPI TTS output."""

    is_native_antigravity_voice = False
    display_label = "Local Offline Voice (not native Antigravity voice)"

    def __init__(
        self,
        model_size: str = "base",
        language: str | None = None,
        speech_threshold: float = 0.005,
        silence_sec: float = 0.85,
        max_utterance_sec: float = 12.0,
        preferred_voice_hint: str = "Finn",
        enable_tts: bool = False,
        prefer_cpu: bool = True,
        language_allowlist: tuple[str, ...] | list[str] = ("ne", "en"),
        voice_task: str = "transcribe",
        on_audio_level: Callable[[float], None] | None = None,
        on_status: Callable[[str], None] | None = None,
        vad_backend: VadBackend | None = None,
        tts_backend: TtsBackend | None = None,
        prompt_download_fn: Callable[[str], bool] | None = None,
    ) -> None:
        thresh = float(speech_threshold)
        if not math.isfinite(thresh) or thresh <= 0.0:
            raise ValueError(f"speech_threshold must be a positive finite number, got {speech_threshold!r}")
        sil = float(silence_sec)
        max_utt = float(max_utterance_sec)
        if not math.isfinite(sil) or sil <= 0.0:
            raise ValueError(f"silence_sec must be a positive finite number, got {silence_sec!r}")
        if not math.isfinite(max_utt) or max_utt <= 0.0:
            raise ValueError(f"max_utterance_sec must be a positive finite number, got {max_utterance_sec!r}")
        norm_task = (voice_task or "transcribe").strip().lower()
        if norm_task not in {"transcribe", "translate"}:
            raise ValueError(f"voice_task must be 'transcribe' or 'translate', got {voice_task!r}")
        self.model_size = model_size
        self.language = None if (not language or language.lower() == "auto") else language.lower()
        self.speech_threshold = thresh
        self.silence_sec = sil
        self.max_utterance_sec = max_utt
        self.enable_tts = enable_tts
        self.prefer_cpu = bool(prefer_cpu)
        self.language_allowlist: tuple[str, ...] = tuple(
            str(code).strip().lower() for code in language_allowlist if str(code).strip()
        )
        self.voice_task = norm_task
        self.on_audio_level = on_audio_level
        self.on_status = on_status
        self._vad: VadBackend = vad_backend if vad_backend is not None else RmsVadBackend(self.speech_threshold)
        self._tts: TtsBackend | None = (
            tts_backend
            if tts_backend is not None
            else (WindowsSpeechFallbackEngine(preferred_voice_hint=preferred_voice_hint) if enable_tts else None)
        )
        self._prompt_download_fn = prompt_download_fn
        self._model = None
        self._model_lock = threading.Lock()
        self.active_device: str = "unloaded"
        self.active_compute_type: str = ""
        self._listen_stop = threading.Event()
        self._listen_thread: threading.Thread | None = None

    def _deps_available(self) -> tuple[bool, str]:
        try:
            import faster_whisper  # noqa: F401
            import sounddevice  # noqa: F401

            return True, ""
        except ImportError as exc:
            return False, f"Missing dependency ({exc.name}). Run via `.venv-gpu\\Scripts\\python.exe` (Python 3.14)."

    def _load_model(self):
        with self._model_lock:
            if self._model is not None:
                return self._model
            if not ensure_whisper_model_downloaded(self.model_size, prompt_fn=self._prompt_download_fn):
                raise RuntimeError(
                    f"Whisper model '{self.model_size}' is not cached and download was not approved."
                )
            from faster_whisper import WhisperModel  # type: ignore[import-not-found]

            # Default to CPU INT8 (0 MiB VRAM) so local VLM (`qwen3-vl:2b`) keeps 100% of RTX 4050 VRAM.
            local_only = is_whisper_model_cached(self.model_size)
            cpu_threads = max(4, min(8, os.cpu_count() or 4))
            attempts = (
                (("cpu", "int8"),)
                if self.prefer_cpu
                else (("cuda", "int8_float16"), ("cpu", "int8"))
            )
            last_err: Exception | None = None
            for device, compute_type in attempts:
                try:
                    kwargs: dict[str, object] = {
                        "device": device,
                        "compute_type": compute_type,
                        "local_files_only": local_only,
                    }
                    if device == "cpu":
                        kwargs["cpu_threads"] = cpu_threads
                    model = WhisperModel(self.model_size, **kwargs)
                    # Probe CUDA runtime lazily when loading so missing cublas64_12.dll falls back immediately.
                    if device == "cuda":
                        silent = np.zeros(SAMPLE_RATE // 2, dtype=np.float32)
                        segs, _info = model.transcribe(silent, beam_size=1, language="en")
                        list(segs)
                    self._model = model
                    self.active_device = device
                    self.active_compute_type = compute_type
                    return model
                except Exception as exc:
                    last_err = exc
                    continue
            raise RuntimeError(f"Failed to load faster-whisper model '{self.model_size}': {last_err}")

    def status(self) -> VoiceStatus:
        ok, err = self._deps_available()
        tts_ok = self._tts.status().tts_available if self._tts is not None else False
        detail = (
            f"model={self.model_size}, lang={self.language or 'auto'}, task={self.voice_task}, "
            f"allowlist={','.join(self.language_allowlist) or 'any'}, device={self.active_device}, "
            f"speech_threshold={self.speech_threshold}"
            if ok
            else err
        )
        return VoiceStatus(
            backend_id="faster-whisper",
            display_label=self.display_label,
            is_native_antigravity_voice=False,
            tts_available=tts_ok,
            stt_available=ok,
            details=detail,
        )

    @staticmethod
    def _filter_segments(segments: list) -> str:
        kept: list[str] = []
        for seg in segments:
            nsp = getattr(seg, "no_speech_prob", None)
            if isinstance(nsp, (int, float)) and not isinstance(nsp, bool) and nsp > 0.6:
                continue
            alp = getattr(seg, "avg_logprob", None)
            if isinstance(alp, (int, float)) and not isinstance(alp, bool) and alp < -1.0:
                continue
            txt = (getattr(seg, "text", "") or "").strip()
            if txt:
                kept.append(txt)
        return " ".join(kept).strip()

    def transcribe_array(self, samples: np.ndarray) -> str:
        """Transcribe a 16 kHz mono float32 numpy buffer into text."""
        if samples.size < SAMPLE_RATE // 5:
            return ""
        model = self._load_model()
        audio = np.asarray(samples, dtype=np.float32).reshape(-1)
        segments, info = model.transcribe(
            audio,
            beam_size=3,
            language=self.language,
            task=self.voice_task,
            condition_on_previous_text=False,
            initial_prompt=DESKTOP_VOICE_INITIAL_PROMPT,
            vad_filter=True,
            without_timestamps=True,
        )
        seg_list = list(segments)
        if self.language is None and self.language_allowlist:
            detected_lang = str(getattr(info, "language", "") or "").strip().lower()
            if detected_lang and detected_lang not in self.language_allowlist:
                retry_segments, _retry_info = model.transcribe(
                    audio,
                    beam_size=3,
                    language=self.language_allowlist[0],
                    task=self.voice_task,
                    condition_on_previous_text=False,
                    initial_prompt=DESKTOP_VOICE_INITIAL_PROMPT,
                    vad_filter=True,
                    without_timestamps=True,
                )
                seg_list = list(retry_segments)
        return self._filter_segments(seg_list)

    def _record_utterance(self, timeout_sec: float = 8.0, stop_evt: threading.Event | None = None) -> np.ndarray:
        import sounddevice as sd  # type: ignore[import-not-found]

        chunks: list[np.ndarray] = []
        pre_roll: collections.deque[np.ndarray] = collections.deque(maxlen=2)
        started = False
        start_wait = time.perf_counter()
        speech_start = 0.0
        last_voice = 0.0

        with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", blocksize=BLOCK_SAMPLES) as stream:
            while True:
                if stop_evt is not None and stop_evt.is_set():
                    return np.empty(0, dtype=np.float32)
                block, _overflow = stream.read(BLOCK_SAMPLES)
                mono = np.asarray(block[:, 0], dtype=np.float32).copy()
                rms = compute_rms(mono)
                if self.on_audio_level is not None:
                    try:
                        self.on_audio_level(rms)
                    except Exception:
                        pass
                is_speech = bool(self._vad.is_speech(mono, SAMPLE_RATE))
                now = time.perf_counter()

                if not started:
                    if is_speech:
                        started = True
                        speech_start = now
                        last_voice = now
                        chunks.extend(pre_roll)
                        pre_roll.clear()
                        chunks.append(mono)
                    elif (now - start_wait) >= timeout_sec:
                        return np.empty(0, dtype=np.float32)
                    else:
                        pre_roll.append(mono)
                else:
                    chunks.append(mono)
                    if is_speech:
                        last_voice = now
                    if (now - last_voice) >= self.silence_sec or (now - speech_start) >= self.max_utterance_sec:
                        break

        return np.concatenate(chunks, axis=0) if chunks else np.empty(0, dtype=np.float32)

    def speak_async(self, text: str) -> None:
        if self._tts is not None and text.strip():
            self._tts.speak_async(text)

    def speak(self, text: str) -> None:
        self.speak_async(text)

    def stop_speaking(self) -> None:
        if self._tts is not None:
            self._tts.stop_speaking()

    def listen_once(self, timeout_sec: int = 8) -> str:
        ok, err = self._deps_available()
        if not ok:
            raise RuntimeError(err)
        samples = self._record_utterance(timeout_sec=float(timeout_sec))
        if samples.size == 0:
            return ""
        return self.transcribe_array(samples)

    def start_continuous_listen(
        self,
        on_transcript: Callable[[str], None],
        on_error: Callable[[str], None] | None = None,
    ) -> bool:
        ok, err = self._deps_available()
        if not ok:
            if on_error is not None:
                on_error(err)
            return False
        if self._listen_thread is not None and self._listen_thread.is_alive():
            return True
        self._listen_stop.clear()

        def _emit_status(msg: str) -> None:
            if self.on_status is not None and not self._listen_stop.is_set():
                try:
                    self.on_status(msg)
                except Exception:
                    pass

        def _loop() -> None:
            try:
                _emit_status(f"Loading offline voice ({self.model_size})...")
                self._load_model()
                _emit_status(f"Listening ({self.model_size} ready) — speak or press Ctrl+Alt+Space.")
            except Exception as exc:
                if on_error is not None:
                    on_error(str(exc))
                return
            consecutive_errors = 0
            while not self._listen_stop.is_set():
                try:
                    samples = self._record_utterance(timeout_sec=4.0, stop_evt=self._listen_stop)
                    consecutive_errors = 0
                    if samples.size == 0 or self._listen_stop.is_set():
                        continue
                    _emit_status("Transcribing speech...")
                    text = self.transcribe_array(samples)
                    if text and not self._listen_stop.is_set():
                        on_transcript(text)
                    elif not self._listen_stop.is_set():
                        _emit_status("Listening — speak clearly or press Ctrl+Alt+Space to type.")
                except Exception as exc:
                    consecutive_errors += 1
                    if on_error is not None and not self._listen_stop.is_set():
                        on_error(str(exc))
                    self._listen_stop.wait(min(5.0, 0.5 * consecutive_errors))

        self._listen_thread = threading.Thread(target=_loop, daemon=True)
        self._listen_thread.start()
        return True

    def stop_continuous_listen(self) -> None:
        self._listen_stop.set()
        self.stop_speaking()
        t = self._listen_thread
        self._listen_thread = None
        if t is not None and t is not threading.current_thread():
            t.join(timeout=2.0)
