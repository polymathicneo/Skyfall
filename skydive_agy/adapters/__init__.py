"""Model adapters for the Skydive-inspired Antigravity desktop assistant."""

from .agy_cli import AgyCliAdapter, ModelUnavailableError
from .agy_sdk_stub import AntigravitySdkAdapter
from .agy_stream import AgyStreamCliAdapter
from .base import AdapterHealth, ModelAdapter
from .gemini_live_persistent import PersistentGeminiLiveSession, ScreenChangeGate
from .gemini_live_webrtc import GeminiLiveWebRTCAdapter
from .gemini_live_ws import GeminiLiveWebSocketAdapter
from .local_openai import LocalOpenAIAdapter
from .scripted_demo import ScriptedDemoAdapter

__all__ = [
    "AdapterHealth",
    "AgyCliAdapter",
    "AgyStreamCliAdapter",
    "AntigravitySdkAdapter",
    "GeminiLiveWebRTCAdapter",
    "GeminiLiveWebSocketAdapter",
    "LocalOpenAIAdapter",
    "ModelAdapter",
    "ModelUnavailableError",
    "PersistentGeminiLiveSession",
    "ScreenChangeGate",
    "ScriptedDemoAdapter",
]
