"""Real-time WebRTC live duplex adapter for Google AI Studio Live Interactions API (`v1beta`).

IMPORTANT HONEST QUOTA & DEPENDENCY DISCLOSURE:
- Requires a SEPARATE `GEMINI_API_KEY` environment variable (Google AI Studio /
  Gemini Developer API). Does NOT use consumer Antigravity App OAuth quota.
- Uses a 3-step lifecycle with mandatory `"store": false`:
  1. `POST /v1beta/interactions`
  2. `POST /v1beta/interactions/{id}/auth_tokens` (short-lived ephemeral token)
  3. `POST /v1beta/interactions/{id}:webrtc` (SDP exchange using an auth_token query parameter;
     the raw `GEMINI_API_KEY` is never passed into client media/WebRTC code)
- Optional WebRTC media transport (`aiortc`) is lazily checked so CLI/HUD startup never breaks
  when optional dependencies are absent. Zero keys are created, stored, or extracted.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable

from PIL import Image

from ..config import AssistantConfig
from ..models import AssistantStep, DesktopAction, parse_assistant_step
from ..safety import redact_sensitive_text
from ..screen import ScreenFrame
from .agy_cli import ModelUnavailableError
from .base import AdapterHealth, ModelAdapter
from .gemini_auth import resolve_gemini_api_key
from .gemini_live_ws import (
    DESKTOP_SYSTEM_INSTRUCTION,
    LiveServerEvent,
    LiveToolCall,
    _normalize_modalities,
    build_desktop_tool_declarations,
    clamp_live_fps,
    parse_live_server_event,
)

GEMINI_INTERACTIONS_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
SUPPORTED_WEBRTC_MODELS = ("gemini-live-1", "gemini-live-duplex-1")
DEFAULT_WEBRTC_MODEL = "gemini-live-1"
WEBRTC_EVENTS_CHANNEL = "events"
_MODEL_UNAVAILABLE_MARKERS = ("not found", "404", "not supported", "unavailable")


def normalize_webrtc_model_name(model: str) -> str:
    """Validate and normalize a WebRTC model name without ever switching models."""
    cleaned = (model or "").strip()
    if cleaned.lower().startswith("models/"):
        cleaned = cleaned[7:].strip()
    if cleaned not in SUPPORTED_WEBRTC_MODELS:
        raise ModelUnavailableError(
            f"Unsupported Gemini Live WebRTC model {model!r}; supported models are "
            f"{SUPPORTED_WEBRTC_MODELS} (no silent model fallback)."
        )
    return cleaned


def check_webrtc_dependencies() -> tuple[bool, str]:
    """Lazily check whether optional `aiortc` is installed without importing it."""
    if importlib.util.find_spec("aiortc") is not None:
        return True, "Optional WebRTC dependency 'aiortc' is available."
    return (
        False,
        "Optional WebRTC dependency 'aiortc' is not installed (ask before running `pip install aiortc`).",
    )


_JSON_SCHEMA_TYPES = frozenset({"OBJECT", "STRING", "INTEGER", "NUMBER", "BOOLEAN", "ARRAY"})


def _lowercase_json_schema(obj: Any) -> Any:
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if k == "type" and isinstance(v, str) and v.upper() in _JSON_SCHEMA_TYPES:
                out[k] = v.lower()
            else:
                out[k] = _lowercase_json_schema(v)
        return out
    if isinstance(obj, list):
        return [_lowercase_json_schema(item) for item in obj]
    return obj


def build_create_interaction_payload(
    model: str = DEFAULT_WEBRTC_MODEL,
    *,
    system_instruction: str = DESKTOP_SYSTEM_INSTRUCTION,
    tool_declarations: list[dict[str, Any]] | None = None,
    response_modalities: tuple[str, ...] | list[str] = ("AUDIO", "TEXT"),
) -> dict[str, Any]:
    """Build Step-1 `POST /v1beta/interactions` body with mandatory `"store": False`."""
    decls = tool_declarations if tool_declarations is not None else build_desktop_tool_declarations()
    modalities = [m.lower() for m in _normalize_modalities(response_modalities)]
    tools = [
        {
            "type": "function",
            "name": str(d["name"]),
            "description": str(d.get("description", "")),
            "parameters": _lowercase_json_schema(d.get("parameters", {})),
        }
        for d in decls
    ]
    return {
        "model": normalize_webrtc_model_name(model),
        "store": False,
        "system_instruction": str(system_instruction),
        "tools": tools,
        "response_modalities": modalities,
    }


def encode_webrtc_user_event(text: str) -> dict[str, Any]:
    return {"event_type": "input", "content": [{"type": "text", "text": text}]}


def encode_webrtc_tool_response(call_id: str, name: str, result: dict[str, Any]) -> dict[str, Any]:
    return {
        "event_type": "function_result",
        "call_id": call_id,
        "name": name,
        "is_error": not result.get("ok", True),
        "result": json.dumps(result),
    }


def encode_webrtc_complete_event() -> dict[str, Any]:
    return {"event_type": "interaction.complete"}


def encode_webrtc_disconnect_event() -> dict[str, Any]:
    return {"event_type": "interaction.disconnect"}


def parse_webrtc_datachannel_event(raw_json: str) -> LiveServerEvent:
    """Parse one event message from the WebRTC `"events"` `RTCDataChannel`."""
    data = json.loads(raw_json)
    if not isinstance(data, dict):
        return LiveServerEvent(error="Non-object DataChannel message")

    # Support BidiGenerateContent-shaped envelopes seamlessly.
    if "serverContent" in data or "toolCall" in data or "setupComplete" in data or "goAway" in data:
        return parse_live_server_event(raw_json)

    ev_type = str(data.get("event_type") or data.get("type", "")).strip().lower()
    if ev_type == "error" or ("error" in data and data["error"]):
        err_str = redact_sensitive_text(str(data.get("error") or data.get("message") or "WebRTC error"))
        model_unavail = any(m in err_str.lower() for m in _MODEL_UNAVAILABLE_MARKERS)
        return LiveServerEvent(error=err_str, model_unavailable=model_unavail)

    if ev_type in ("interaction.complete", "interaction.completed", "turn.complete"):
        return LiveServerEvent(turn_complete=True)

    if ev_type in ("interrupted", "output.interrupted"):
        return LiveServerEvent(interrupted=True)

    if ev_type == "output.transcript.delta" and (
        data.get("source") == "user" or data.get("transcription_type") == "interim"
    ):
        return LiveServerEvent()
    if ev_type in ("transcript", "response.text.delta", "output.transcript.delta"):
        text = data.get("text") or data.get("delta") or ""
        return LiveServerEvent(text_deltas=(str(text),) if text else ())

    if ev_type in ("tool_call", "function_call"):
        calls_raw = data.get("function_calls") or data.get("functionCalls")
        if calls_raw is None:
            calls_raw = [data]
        parsed_calls: list[LiveToolCall] = []
        for fc in calls_raw:
            if not isinstance(fc, dict):
                continue
            call_id = str(fc.get("call_id") or fc.get("id", ""))
            name = str(fc.get("name", "desktop_action"))
            if name != "desktop_action":
                continue
            args = fc.get("args") or fc.get("arguments") or {}
            if isinstance(args, str):
                args = json.loads(args)
            if isinstance(args, dict):
                step = parse_assistant_step(
                    {
                        "spoken_response": "",
                        "status_summary": name,
                        "done": False,
                        "actions": [args],
                    }
                )
                if step.actions:
                    parsed_calls.append(LiveToolCall(call_id=call_id, name=name, action=step.actions[0]))
        return LiveServerEvent(tool_calls=tuple(parsed_calls))

    return LiveServerEvent()


def _normalize_ice_foundations(sdp: str) -> str:
    """Gemini can omit the ICE foundation. aiortc needs it before the component ID."""
    lines = sdp.splitlines(keepends=True)
    for index, line in enumerate(lines):
        if re.match(r"^a=candidate:[ \t]+\d+\s+(udp|tcp|ssltcp)\s", line, re.I):
            lines[index] = f"a=candidate:g{index} " + line.removeprefix("a=candidate:").lstrip()
    return "".join(lines)


def _create_aiortc_peer(
    image: Image.Image, max_fps: float, on_audio: Callable[[bytes, int], None] | None = None,
) -> Any:
    """Lazily construct an `aiortc` RTCPeerConnection with `"events"` DataChannel."""
    ok, msg = check_webrtc_dependencies()
    if not ok:
        raise RuntimeError(msg)
    from aiortc import AudioStreamTrack, RTCPeerConnection  # type: ignore[import-not-found]
    from aiortc import VideoStreamTrack  # type: ignore[import-not-found]

    pc = RTCPeerConnection()
    rgb = image.convert("RGB")
    if rgb.width > 1280:
        ratio = 1280 / float(rgb.width)
        rgb = rgb.resize((1280, max(1, int(round(rgb.height * ratio)))), Image.Resampling.BILINEAR)

    class _StaticScreenTrack(VideoStreamTrack):
        def __init__(self) -> None:
            super().__init__()
            self._min_interval = 1.0 / clamp_live_fps(max_fps)
            self._first = True

        async def recv(self):
            from av import VideoFrame  # type: ignore[import-not-found]

            if not self._first:
                await asyncio.sleep(self._min_interval)
            self._first = False
            pts, time_base = await self.next_timestamp()
            frame = VideoFrame.from_image(rgb)
            frame.pts = pts
            frame.time_base = time_base
            return frame

    pc.addTrack(_StaticScreenTrack())
    # The base aiortc track generates silence. Voice commands remain locally transcribed.
    pc.addTrack(AudioStreamTrack())
    dc = pc.createDataChannel(WEBRTC_EVENTS_CHANNEL)
    return _AiortcPeerHandle(pc, dc, on_audio)


class _AiortcPeerHandle:
    """Thin async wrapper unifying `aiortc` with mockable peer objects for unit tests."""

    def __init__(self, pc: Any, dc: Any, on_audio: Callable[[bytes, int], None] | None = None) -> None:
        self._pc = pc
        self._dc = dc
        self._queue: asyncio.Queue[str | None] = asyncio.Queue()
        self._ready = asyncio.Event()
        dc.on("open", self._ready.set)
        self._audio_tasks: list[asyncio.Task] = []

        async def _receive_audio(track: Any) -> None:
            from aiortc.mediastreams import MediaStreamError
            from av import AudioResampler

            resampler = AudioResampler(format="s16", layout="mono", rate=24000)
            try:
                while True:
                    frame = await track.recv()
                    if on_audio is not None:
                        for chunk in resampler.resample(frame):
                            on_audio(chunk.to_ndarray().tobytes(), 24000)
            except MediaStreamError:
                return

        @pc.on("track")
        def _on_track(track: Any) -> None:
            if track.kind == "audio":
                self._audio_tasks.append(asyncio.create_task(_receive_audio(track)))

        def _on_message(message: Any) -> None:
            self._queue.put_nowait(message if isinstance(message, str) else bytes(message).decode("utf-8"))

        # Gemini sends replies on its own events channel alongside our outbound one.
        dc.on("message", _on_message)

        @pc.on("datachannel")
        def _on_datachannel(channel: Any) -> None:
            if channel.label == WEBRTC_EVENTS_CHANNEL:
                channel.on("message", _on_message)

        @dc.on("close")
        def _on_close() -> None:
            self._ready.set()
            self._queue.put_nowait(None)

    async def create_offer_sdp(self) -> str:
        offer = await self._pc.createOffer()
        await self._pc.setLocalDescription(offer)
        return str(self._pc.localDescription.sdp)

    async def set_answer_sdp(self, answer_sdp: str) -> None:
        from aiortc import RTCSessionDescription  # type: ignore[import-not-found]

        await self._pc.setRemoteDescription(
            RTCSessionDescription(sdp=_normalize_ice_foundations(answer_sdp), type="answer")
        )
        # setRemoteDescription returns before ICE/DTLS and the data channel are ready.
        try:
            await asyncio.wait_for(self._ready.wait(), timeout=15.0)
        except TimeoutError:
            raise RuntimeError("WebRTC data channel timed out after successful authentication.") from None
        if self._dc.readyState != "open":
            raise RuntimeError("WebRTC data channel closed before opening.")

    async def send_event(self, payload: dict[str, Any]) -> None:
        self._dc.send(json.dumps(payload))

    async def recv_event(self, timeout_sec: float = 15.0) -> str | None:
        try:
            return await asyncio.wait_for(self._queue.get(), timeout=timeout_sec)
        except TimeoutError:
            raise RuntimeError("WebRTC connected but timed out waiting for a Gemini response.") from None

    async def close(self) -> None:
        for task in self._audio_tasks:
            task.cancel()
        await asyncio.gather(*self._audio_tasks, return_exceptions=True)
        try:
            self._dc.close()
        except Exception:
            pass
        try:
            await self._pc.close()
        except Exception:
            pass


class GeminiLiveWebRTCAdapter(ModelAdapter):
    """WebRTC live duplex adapter for Google AI Studio `v1beta/interactions`."""

    name = "gemini-live-webrtc"

    def __init__(
        self,
        config: AssistantConfig,
        *,
        api_key: str | None = None,
        base_url: str = GEMINI_INTERACTIONS_BASE_URL,
        urlopen: Callable[..., Any] | None = None,
        peer_factory: Callable[[Image.Image, float], Any] | None = None,
    ) -> None:
        self.config = config
        self._api_key = resolve_gemini_api_key(api_key)
        self.base_url = base_url.rstrip("/")
        self._urlopen = urlopen or urllib.request.urlopen
        self._peer_factory = peer_factory
        raw_model = getattr(config, "live_ws_model", DEFAULT_WEBRTC_MODEL) or DEFAULT_WEBRTC_MODEL
        self.live_model = normalize_webrtc_model_name(raw_model)
        self.live_fps = clamp_live_fps(getattr(config, "live_fps", 1.0))
        # Supported v1beta/interactions live models require single-modality AUDIO output.
        self.response_modalities: tuple[str, ...] = ("AUDIO",)

    def _redact(self, text: str) -> str:
        safe = redact_sensitive_text(text)
        if self._api_key:
            safe = safe.replace(self._api_key, "<REDACTED>")
        return safe

    def _http_post(
        self,
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        timeout: float = 20.0,
        *,
        auth_token: str = "",
    ) -> tuple[dict[str, Any] | None, str]:
        body_bytes = json.dumps(payload).encode("utf-8")
        req_headers = {"Content-Type": "application/json", **headers}
        # Never include the token-bearing URL or exception chain in diagnostics.
        target = url
        if auth_token:
            target += "?" + urllib.parse.urlencode({"auth_token": auth_token})
        req = urllib.request.Request(target, data=body_bytes, headers=req_headers, method="POST")
        try:
            with self._urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:300]
            except Exception:
                pass
            finally:
                try:
                    exc.close()
                except Exception:
                    pass
            if exc.code == 429:
                delay = re.search(r"retry in ([0-9hms. ]+)", err_body, re.IGNORECASE)
                retry = f" Retry in {delay[1].strip()}." if delay else ""
                raise RuntimeError(f"HTTP 429: {self.live_model} rate limit reached.{retry}") from None
            if exc.code in (401, 403):
                credential = "WebRTC session token" if auth_token else "Gemini API key or model access"
                raise RuntimeError(f"HTTP {exc.code}: Google rejected the {credential}.") from None
            safe_err = "SDP exchange failed." if auth_token else self._redact(err_body)
            if exc.code == 404 or "not found" in safe_err.lower():
                raise ModelUnavailableError(
                    f"Gemini Live WebRTC model '{self.live_model}' or endpoint is unavailable "
                    f"(HTTP {exc.code}). Stopping without switching models. Details: {safe_err}"
                ) from None
            raise RuntimeError(f"WebRTC HTTP {exc.code} from {url}: {safe_err}") from None
        except Exception as exc:
            if auth_token:
                raise RuntimeError(f"WebRTC SDP request failed ({type(exc).__name__}).") from None
            raise RuntimeError(f"WebRTC request failed for {url}: {self._redact(str(exc))}") from exc

        stripped = raw.strip()
        if not stripped:
            return None, ""
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                return parsed, stripped
        except json.JSONDecodeError:
            pass
        return None, stripped

    def health_check(self) -> AdapterHealth:
        if not self._api_key:
            return AdapterHealth(
                name=self.name,
                ready=False,
                authenticated=False,
                uses_existing_agy_quota=False,
                details=(
                    "Separate GEMINI_API_KEY is not set. WebRTC live duplex streaming "
                    "does NOT reuse consumer Antigravity App OAuth quota. No API key was created or extracted."
                ),
                action_required=(
                    "Set `$env:GEMINI_API_KEY` in PowerShell only if you explicitly want separate "
                    "Gemini Developer API access, or use `--live-transport local`."
                ),
            )
        if self._peer_factory is None:
            deps_ok, deps_msg = check_webrtc_dependencies()
            if not deps_ok:
                return AdapterHealth(
                    name=self.name,
                    ready=False,
                    authenticated=True,
                    uses_existing_agy_quota=False,
                    details=f"GEMINI_API_KEY detected for {self.live_model}, but {deps_msg}",
                    action_required="Ask before installing `aiortc` or switch to `--live-transport ws` / `local`.",
                )
        return AdapterHealth(
            name=self.name,
            ready=True,
            authenticated=True,
            uses_existing_agy_quota=False,
            details=(
                f"GEMINI_API_KEY detected for {self.live_model} via WebRTC v1beta/interactions "
                "(separate API billing — NOT consumer Antigravity OAuth quota)."
            ),
        )

    def create_interaction(self, initial_request: str = "") -> str:
        """Step 1: Create an interaction with mandatory `"store": False`."""
        url = f"{self.base_url}/interactions"
        payload = build_create_interaction_payload(
            model=self.live_model,
            response_modalities=self.response_modalities,
        )
        if initial_request:
            # Duplex rejects discrete text turns after the session has opened.
            payload["input"] = initial_request
            payload["input_mode"] = "silent"
            payload["system_instruction"] += (
                " Speak first. Respond to the initial user request as soon as the first screen frame arrives."
            )
        data, raw = self._http_post(url, payload, headers={"x-goog-api-key": self._api_key})
        if not data:
            raise RuntimeError(f"Empty/non-JSON response from create_interaction: {self._redact(raw[:200])}")
        interaction_id = str(data.get("id") or "").strip()
        if not interaction_id and isinstance(data.get("name"), str):
            interaction_id = data["name"].rstrip("/").split("/")[-1].strip()
        if not interaction_id:
            raise RuntimeError("create_interaction response did not include an interaction id.")
        return interaction_id

    def mint_ephemeral_token(self, interaction_id: str) -> str:
        """Step 2: Mint a short-lived interaction-scoped ephemeral token."""
        url = f"{self.base_url}/interactions/{interaction_id}/auth_tokens"
        data, raw = self._http_post(url, {}, headers={"x-goog-api-key": self._api_key})
        if not data:
            raise RuntimeError(f"Empty/non-JSON response from auth_tokens: {self._redact(raw[:200])}")
        token = str(data.get("token") or data.get("auth_token") or data.get("accessToken") or "").strip()
        if not token:
            raise RuntimeError("auth_tokens response did not include an ephemeral token.")
        if token == self._api_key:
            raise RuntimeError("Refusing to pass raw GEMINI_API_KEY into WebRTC media signaling.")
        return token

    def exchange_sdp(self, interaction_id: str, ephemeral_token: str, offer_sdp: str) -> str:
        """Exchange the SDP offer with the interaction-scoped token only."""
        if not ephemeral_token or ephemeral_token == self._api_key:
            raise RuntimeError("exchange_sdp requires a short-lived ephemeral token, never raw GEMINI_API_KEY.")
        url = f"{self.base_url}/interactions/{interaction_id}:webrtc"
        data, _ = self._http_post(
            url,
            {"offer_sdp": offer_sdp},
            headers={},
            auth_token=ephemeral_token,
        )
        answer = data.get("answer_sdp") if data else None
        if not isinstance(answer, str) or not answer.strip():
            raise RuntimeError("WebRTC SDP exchange returned no answer_sdp.")
        return answer

    def revoke_ephemeral_token(self, interaction_id: str, ephemeral_token: str) -> None:
        """Invalidate the interaction token after closing the media connection."""
        if not interaction_id or not ephemeral_token or ephemeral_token == self._api_key:
            return
        suffix = urllib.parse.quote(ephemeral_token.removeprefix("auth_tokens/"), safe="")
        url = f"{self.base_url}/interactions/{interaction_id}/auth_tokens/{suffix}"
        try:
            req = urllib.request.Request(url, headers={"x-goog-api-key": self._api_key}, method="DELETE")
            with self._urlopen(req, timeout=5.0):
                pass
        except urllib.error.HTTPError as exc:
            exc.close()
        except Exception:
            pass

    async def run_webrtc_turn(
        self,
        user_request: str,
        image: Image.Image,
        *,
        execute_action: Callable[[DesktopAction], tuple[bool, str]] | None = None,
        on_text: Callable[[str], None] | None = None,
        on_audio: Callable[[bytes, int], None] | None = None,
        on_interrupted: Callable[[], None] | None = None,
        should_abort: Callable[[], bool] | None = None,
        max_events: int = 50,
    ) -> tuple[list[str], list[DesktopAction]]:
        actions: list[DesktopAction] = []
        texts: list[str] = []
        interaction_id = ""
        ephemeral_token = ""
        peer: Any | None = None

        def _aborted() -> bool:
            return bool(should_abort is not None and should_abort())

        def _play_audio(pcm: bytes, rate: int) -> None:
            if on_audio is not None and not _aborted():
                on_audio(pcm, rate)

        try:
            if _aborted():
                if on_interrupted is not None:
                    on_interrupted()
                return texts, actions
            duplex = self.live_model == "gemini-live-duplex-1"
            interaction_id = self.create_interaction(user_request if duplex else "")
            ephemeral_token = self.mint_ephemeral_token(interaction_id)
            if self._peer_factory is not None:
                peer = self._peer_factory(image, self.live_fps)
            else:
                peer = _create_aiortc_peer(image, self.live_fps, _play_audio if on_audio else None)

            offer_sdp = await peer.create_offer_sdp()
            answer_sdp = self.exchange_sdp(interaction_id, ephemeral_token, offer_sdp)
            await peer.set_answer_sdp(answer_sdp)
            if _aborted():
                if on_interrupted is not None:
                    on_interrupted()
                return texts, actions

            if not duplex:
                await peer.send_event(encode_webrtc_user_event(user_request))
            responding = False
            for _ in range(max_events):
                if _aborted():
                    if on_interrupted is not None:
                        on_interrupted()
                    break
                raw = await peer.recv_event()
                if raw is None:
                    break
                message = json.loads(raw)
                if isinstance(message, dict) and message.get("event_type") == "interaction.status_update":
                    status = message.get("status")
                    if status == "in_progress":
                        responding = True
                    if status == "idle" and (responding or texts or actions):
                        break
                    if status in ("failed", "cancelled"):
                        raise RuntimeError(f"Gemini interaction {status}.")
                    continue
                event = parse_webrtc_datachannel_event(raw)
                if event.error:
                    if event.model_unavailable:
                        raise ModelUnavailableError(
                            f"Requested Gemini Live WebRTC model '{self.live_model}' is unavailable. "
                            f"Stopping without switching models. Details: {event.error}"
                        )
                    raise RuntimeError(event.error)
                if event.interrupted and on_interrupted is not None:
                    on_interrupted()
                for delta in event.text_deltas:
                    texts.append(delta)
                    if on_text is not None:
                        on_text(delta)
                for chunk in event.audio_chunks:
                    if _aborted():
                        if on_interrupted is not None:
                            on_interrupted()
                        return texts, actions
                    if on_audio is not None:
                        on_audio(chunk, 24000)
                for call in event.tool_calls:
                    if _aborted():
                        if on_interrupted is not None:
                            on_interrupted()
                        return texts, actions
                    actions.append(call.action)
                    if execute_action is not None:
                        ok, note = execute_action(call.action)
                    else:
                        ok, note = True, f"queued {call.action.type}"
                    await peer.send_event(
                        encode_webrtc_tool_response(
                            call.call_id,
                            call.name,
                            {"ok": ok, "detail": self._redact(note)},
                        )
                    )
                if event.turn_complete:
                    break
        finally:
            if peer is not None:
                try:
                    await peer.send_event(encode_webrtc_complete_event())
                except Exception:
                    pass
                try:
                    await peer.send_event(encode_webrtc_disconnect_event())
                except Exception:
                    pass
                try:
                    await peer.close()
                except Exception:
                    pass
            if interaction_id and ephemeral_token:
                self.revoke_ephemeral_token(interaction_id, ephemeral_token)
        return texts, actions

    def plan_step_from_image(
        self,
        user_request: str,
        image: Image.Image,
        *,
        execute_action: Callable[[DesktopAction], tuple[bool, str]] | None = None,
        on_text: Callable[[str], None] | None = None,
        on_audio: Callable[[bytes, int], None] | None = None,
        on_interrupted: Callable[[], None] | None = None,
        should_abort: Callable[[], bool] | None = None,
    ) -> AssistantStep:
        health = self.health_check()
        if not health.ready:
            raise RuntimeError(f"{health.details} {health.action_required}".strip())

        try:
            texts, actions = asyncio.run(
                self.run_webrtc_turn(
                    user_request,
                    image,
                    execute_action=execute_action,
                    on_text=on_text,
                    on_audio=on_audio,
                    on_interrupted=on_interrupted,
                    should_abort=should_abort,
                )
            )
        except ModelUnavailableError:
            raise
        except Exception as exc:
            raise RuntimeError(
                f"Gemini Live WebRTC error (model={self.live_model}): {self._redact(str(exc))}"
            ) from None

        spoken = "".join(texts).strip()
        return AssistantStep(
            spoken_response=spoken,
            status_summary="Live WebRTC step" if actions else "Live WebRTC reply",
            actions=tuple(actions),
            done=True,
        )

    def plan_step(
        self,
        user_request: str,
        frame: ScreenFrame,
        history: list[str],
    ) -> AssistantStep:
        with Image.open(frame.path) as img:
            rgb = img.convert("RGB")
        return self.plan_step_from_image(user_request, rgb)
