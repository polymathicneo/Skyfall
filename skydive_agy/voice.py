"""Voice abstraction with an explicitly labeled Windows Speech Fallback backend.

IMPORTANT:
Antigravity's native Voice Mode (`agy` `/voice live` or `F6`, and the Antigravity App
"Start Voice mode") is interactive-only and does NOT expose a documented programmatic API
for external desktop overlays. Therefore, `WindowsSpeechFallbackEngine` below uses
Windows built-in `System.Speech` and is ALWAYS labeled as a separate Windows fallback,
never as native Antigravity voice.
"""

from __future__ import annotations

import subprocess
import sys
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class VoiceStatus:
    backend_id: str
    display_label: str
    is_native_antigravity_voice: bool
    tts_available: bool
    stt_available: bool
    details: str


class VoiceEngine(ABC):
    """Interface for spoken input and output backends."""

    backend_id: str = "none"
    display_label: str = "Voice Disabled"
    is_native_antigravity_voice: bool = False

    @abstractmethod
    def status(self) -> VoiceStatus:
        """Report voice backend availability and whether it is native Antigravity voice."""

    @abstractmethod
    def speak_async(self, text: str) -> None:
        """Speak text non-blocking, interrupting any prior utterance."""

    @abstractmethod
    def stop_speaking(self) -> None:
        """Stop any currently playing speech."""

    @abstractmethod
    def listen_once(self, timeout_sec: int = 8) -> str | None:
        """Capture a single spoken utterance and return its transcript, or None."""

    def start_continuous_listen(
        self,
        on_transcript: Callable[[str], None],
        on_error: Callable[[str], None] | None = None,
    ) -> bool:
        """Start continuous hands-free dictation stream if supported by backend."""
        return False

    def stop_continuous_listen(self) -> None:
        """Stop continuous dictation stream if running."""
        return None


class NullVoiceEngine(VoiceEngine):
    """No-op voice backend used for `--voice-backend none` and headless tests."""

    backend_id = "none"
    display_label = "Voice Disabled (no speech backend)"
    is_native_antigravity_voice = False

    def __init__(self) -> None:
        self.spoken_history: list[str] = []

    def status(self) -> VoiceStatus:
        return VoiceStatus(
            backend_id=self.backend_id,
            display_label=self.display_label,
            is_native_antigravity_voice=False,
            tts_available=False,
            stt_available=False,
            details="Voice disabled by configuration.",
        )

    def speak_async(self, text: str) -> None:
        if text.strip():
            self.spoken_history.append(text.strip())

    def stop_speaking(self) -> None:
        return None

    def listen_once(self, timeout_sec: int = 8) -> str | None:
        return None


class WindowsSpeechFallbackEngine(VoiceEngine):
    """Windows built-in System.Speech fallback (NOT native Antigravity voice)."""

    backend_id = "windows-fallback"
    display_label = "Windows Speech Fallback (not native Antigravity voice)"
    is_native_antigravity_voice = False

    def __init__(self, preferred_voice_hint: str = "Finn") -> None:
        self.preferred_voice_hint = preferred_voice_hint
        self._proc_lock = threading.Lock()
        self._tts_proc: subprocess.Popen[str] | None = None
        self._stt_proc: subprocess.Popen[str] | None = None
        self._stt_stop = threading.Event()

    def status(self) -> VoiceStatus:
        if sys.platform != "win32":
            return VoiceStatus(
                backend_id=self.backend_id,
                display_label=self.display_label,
                is_native_antigravity_voice=False,
                tts_available=False,
                stt_available=False,
                details="Windows System.Speech is only available on Windows.",
            )
        script = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            "$voices = @($s.GetInstalledVoices() | ForEach-Object { $_.VoiceInfo.Name }); "
            "$recs = @([System.Speech.Recognition.SpeechRecognitionEngine]::InstalledRecognizers() "
            "| ForEach-Object { $_.Description }); "
            "Write-Output ('VOICES=' + ($voices -join '|')); "
            "Write-Output ('RECS=' + ($recs -join '|'))"
        )
        try:
            res = subprocess.run(
                ["powershell", "-NoProfile", "-Command", script],
                capture_output=True,
                text=True,
                timeout=8,
                check=False,
            )
            voices = ""
            recs = ""
            for line in res.stdout.splitlines():
                if line.startswith("VOICES="):
                    voices = line.split("=", 1)[1].strip()
                elif line.startswith("RECS="):
                    recs = line.split("=", 1)[1].strip()
            tts_ok = bool(voices)
            stt_ok = bool(recs)
            details = (
                f"Separate Windows System.Speech fallback (voices: {voices or 'none'}; "
                f"recognizers: {recs or 'none'}). Native Antigravity Voice Mode is interactive-only."
            )
            return VoiceStatus(
                backend_id=self.backend_id,
                display_label=self.display_label,
                is_native_antigravity_voice=False,
                tts_available=tts_ok,
                stt_available=stt_ok,
                details=details,
            )
        except Exception as exc:
            return VoiceStatus(
                backend_id=self.backend_id,
                display_label=self.display_label,
                is_native_antigravity_voice=False,
                tts_available=False,
                stt_available=False,
                details=f"Could not probe Windows System.Speech: {exc}",
            )

    def stop_speaking(self) -> None:
        with self._proc_lock:
            if self._tts_proc is not None and self._tts_proc.poll() is None:
                try:
                    self._tts_proc.terminate()
                except OSError:
                    pass
            self._tts_proc = None

    def speak_async(self, text: str) -> None:
        cleaned = text.strip()
        if not cleaned or sys.platform != "win32":
            return
        self.stop_speaking()
        # Pass text via stdin so no shell escaping issues occur.
        safe_hint = self.preferred_voice_hint.replace("'", "''")
        ps_script = (
            "Add-Type -AssemblyName System.Speech; "
            "$t = [Console]::In.ReadToEnd(); "
            "if (-not [string]::IsNullOrWhiteSpace($t)) { "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            f"$hint = '{safe_hint}'; "
            "$match = $s.GetInstalledVoices() | Where-Object { $_.VoiceInfo.Name -like \"*$hint*\" } | Select-Object -First 1; "
            "if ($match) { $s.SelectVoice($match.VoiceInfo.Name) }; "
            "$s.Speak($t) }"
        )
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            proc = subprocess.Popen(
                ["powershell", "-NoProfile", "-Command", ps_script],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                text=True,
                creationflags=creationflags,
            )
            with self._proc_lock:
                self._tts_proc = proc
            assert proc.stdin is not None
            proc.stdin.write(cleaned)
            proc.stdin.close()
        except Exception:
            with self._proc_lock:
                self._tts_proc = None

    def listen_once(self, timeout_sec: int = 8) -> str | None:
        if sys.platform != "win32":
            return None
        timeout = max(2, int(timeout_sec))
        ps_script = (
            "Add-Type -AssemblyName System.Speech; "
            "try { "
            "$info = [System.Speech.Recognition.SpeechRecognitionEngine]::InstalledRecognizers() | Select-Object -First 1; "
            "if (-not $info) { [Console]::Error.WriteLine('No Windows Speech recognizer installed.'); exit 2 }; "
            "$r = New-Object System.Speech.Recognition.SpeechRecognitionEngine($info); "
            "$r.LoadGrammar((New-Object System.Speech.Recognition.DictationGrammar)); "
            "$r.SetInputToDefaultAudioDevice(); "
            f"$res = $r.Recognize([TimeSpan]::FromSeconds({timeout})); "
            "if ($res -and $res.Text) { Write-Output $res.Text } "
            "} catch { Write-Error $_.Exception.Message; exit 2 }"
        )
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            res = subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_script],
                capture_output=True,
                text=True,
                timeout=timeout + 5,
                check=False,
                creationflags=creationflags,
            )
            if res.returncode != 0:
                return None
            transcript = res.stdout.strip()
            return transcript or None
        except Exception:
            return None

    def start_continuous_listen(
        self,
        on_transcript: Callable[[str], None],
        on_error: Callable[[str], None] | None = None,
    ) -> bool:
        """Stream recognized phrases continuously via Windows System.Speech (NOT native Antigravity voice)."""
        if sys.platform != "win32":
            if on_error:
                on_error("Windows System.Speech continuous dictation is Windows-only.")
            return False
        self.stop_continuous_listen()
        self._stt_stop.clear()

        ps_script = (
            "Add-Type -AssemblyName System.Speech; "
            "$ErrorActionPreference = 'Stop'; "
            "try { "
            "$info = [System.Speech.Recognition.SpeechRecognitionEngine]::InstalledRecognizers() | Select-Object -First 1; "
            "if (-not $info) { [Console]::Error.WriteLine('No Windows Speech recognizer installed.'); exit 2 }; "
            "$r = New-Object System.Speech.Recognition.SpeechRecognitionEngine($info); "
            "$r.LoadGrammar((New-Object System.Speech.Recognition.DictationGrammar)); "
            "$r.SetInputToDefaultAudioDevice(); "
            "while ($true) { "
            "  $res = $r.Recognize([TimeSpan]::FromSeconds(4)); "
            "  if ($res -and -not [string]::IsNullOrWhiteSpace($res.Text)) { "
            "    [Console]::Out.WriteLine($res.Text); [Console]::Out.Flush() "
            "  } "
            "} "
            "} catch { [Console]::Error.WriteLine($_.Exception.Message); exit 2 }"
        )
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            proc = subprocess.Popen(
                ["powershell", "-NoProfile", "-Command", ps_script],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                creationflags=creationflags,
            )
        except Exception as exc:
            if on_error:
                on_error(f"Could not start Windows Speech Fallback listener: {exc}")
            return False

        with self._proc_lock:
            self._stt_proc = proc

        def _read_stdout() -> None:
            assert proc.stdout is not None
            try:
                for raw_line in proc.stdout:
                    if self._stt_stop.is_set():
                        break
                    text = raw_line.strip()
                    if text:
                        on_transcript(text)
            except Exception as exc:
                if not self._stt_stop.is_set() and on_error:
                    on_error(str(exc))
            finally:
                try:
                    proc.stdout.close()
                except Exception:
                    pass

        def _read_stderr() -> None:
            assert proc.stderr is not None
            try:
                err = proc.stderr.read().strip()
                if err and not self._stt_stop.is_set() and on_error:
                    on_error(err)
            except Exception:
                pass
            finally:
                try:
                    proc.stderr.close()
                except Exception:
                    pass

        threading.Thread(target=_read_stdout, daemon=True).start()
        threading.Thread(target=_read_stderr, daemon=True).start()
        return True

    def stop_continuous_listen(self) -> None:
        self._stt_stop.set()
        with self._proc_lock:
            proc = self._stt_proc
            self._stt_proc = None
        if proc is not None:
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=2)
                except Exception:
                    try:
                        proc.kill()
                        proc.wait(timeout=1)
                    except Exception:
                        pass
            for pipe in (proc.stdout, proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except Exception:
                        pass
