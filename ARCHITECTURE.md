# Architecture, Skydive Findings & Gap Analysis

## 1. Local Skydive Read-Only Inspection (Observations vs. Hypotheses vs. Unknowns)

Inspected the locally installed ChatGPT/Codex Windows package (`OpenAI.Codex_26.1218.6710.0_x64__2p2nqsd0c76g0\`) read-only, without extracting credentials, bypassing security, or probing privileged OS boundaries.

### Direct Observations (Verified Static Files, Process List & Manifest Declarations)
- Package `OpenAI.Codex` (`26.1218.6710.0`) and companion `OpenAI.CodexPrimaryRuntime.v26-1221-1159-0` (`26.1221.1159.0`).
- Running processes observed: multiple `ChatGPT.exe` processes and `Skydive.exe` (PID `33516` during inspection; standard-user WMI returned empty `ExecutablePath`/`CommandLine`).
- `AppxManifest.xml` declares `Id="Skydive"` (`app/ChatGPT.exe --open-skydive`, alias `openai-skydive-taskbar.exe` → `app/resources/skydive/Skydive.exe`) and capabilities `runFullTrust`, `uiAccess`, `graphicsCaptureProgrammatic`, `graphicsCaptureWithoutBorder`, `microphone`, and `localSystemServices`. **Manifest declarations do not by themselves prove actual runtime elevation, token privileges, UIPI bypass, or active API calls.**
- Files present under `app\resources\skydive\`: `Skydive.exe`, Swift/Foundation DLLs, WinUI 3 DLLs, `SkydiveRTC.dll` (~10.5 MB), `CUACursor.tiff`, `Skydive.xaml` (`Blossom`, `Waveform`, `StopHint`, `DockedCursor`, `IceCursor`, `GhostCursor`), `ComposerMaterial.xaml`, and `NoticePill.xaml`.
- Files present under `app\resources\native\` & `cua_node\`: `dictation-ducking.exe`, `hid-topology-watcher.node`, `shared-texture.node`, `pixelmatch`, `sharp`, `playwright-core`.

### Hypotheses (NOT Established Facts)
- **Possible WebRTC streaming:** Presence of `SkydiveRTC.dll` on disk and `graphicsCaptureWithoutBorder` in `AppxManifest.xml` does **not** establish continuous WebRTC screen or audio streaming. It is strictly a hypothesis; **actual runtime transport, capture loop, and audio/video flow are UNKNOWN**.
- **Possible host/companion split:** `ChatGPT.exe` likely manages auth/lifecycle while `Skydive.exe` renders the overlay/HUD. Actual IPC protocol and runtime flow are **UNKNOWN**.
- **Helper roles:** Filenames such as `dictation-ducking.exe` and `hid-topology-watcher.node` suggest audio ducking and physical input watching, but runtime invocation is **UNKNOWN**.

### Explicit Unknowns (Not Inspected by Design)
- Actual runtime transport, screen/audio streaming protocol, and IPC payloads.
- Actual process elevation, token privileges, or `uiAccess` enforcement at runtime.
- Credential/OAuth internals, server-side model weights, and compiled Swift internals.

---

## 2. Confirmed Capabilities vs. Unverified / Blocked Items

| Area | Status | Evidence |
|---|---|---|
| Local `agy.exe` discovery | **Confirmed** | Found at `C:\Users\Neo\.gemini\bin\agy.exe`. |
| `agy.exe` flags (`--print`, `--output-format json`, `--json-schema`, `--add-dir`, `--model`, `--effort`, `--conversation`, `--print-timeout`) | **Confirmed** | Verified via `agy.exe --help`. |
| `agy.exe` shares Antigravity App login session | **Confirmed: NO** | Required separate interactive `Continue with Google` sign-in; after signing in, `agy.exe usage` exited `0` (`79%` 5-hour / `60%` weekly Gemini remaining). |
| `agy.exe models` catalog check | **Catalog observed; both models verified live** | `agy.exe models 2>&1` exited `1` in PowerShell due to stderr `"Fetching available models..."`; direct run returned `TRUE_EXIT=0` (23 lines). Both `gemini-4-carbon-medium` and `gemini-helium-medium` subsequently passed live `--json-schema` tests separately. |
| Synthetic image understanding via `agy.exe` using existing account quota | **Confirmed: YES** | `python verify_agy_vision.py` exited `0`, returned `"TEST BUTTON 42\nGreen\n"` in `11.85s` (`16,820` tokens) without `--dangerously-skip-permissions`. |
| Carbon Medium & Helium Medium `--json-schema` grounding | **Confirmed separately (no silent switching)** | `gemini-4-carbon-medium`: `EXIT_CARBON=0`, `34.43s`, exact `[48,80,340,170]` / `(194,125)`. `gemini-helium-medium`: `EXIT_HELIUM=0`, `10.61s`, exact `[48,80,340,170]` / `(194,125)`. Raises `ModelUnavailableError` instead of switching. |
| Dual-monitor mixed-DPI virtual desktop | **Confirmed live (dry-run)** | `DISPLAY1` `1920x1080` @ **125%** + `DISPLAY5` `1920x1080` @ **100%** (`3840x1080` virtual); `--stage displays` and `--stage dry-run-capture` both passed (`EXIT=0`). |
| Real desktop dry-run capture + auto-purge | **Confirmed: YES** | `dry-run-capture` described both monitors accurately, returned valid `highlight`, and auto-purged 1 frame file. |
| Harmless live Notepad launch & typing | **Confirmed: YES** | `notepad-harmless` exited `0` (`open_app('notepad')`, `type_text('Skydive-AGY harmless test (not saved).')`). |
| Offline unit & UI smoke suite | **Confirmed: 44/44 OK** | `python -m unittest discover -s tests -v`: `Ran 44 tests in 0.839s — OK` (`EXIT_TESTS=0`). |
| Pre-warmed two-agent `DualAgentRuntime` (`ObserverAgent` + `ExecutorAgent`) | **Confirmed (synthetic dry-run)** | `54/54` tests OK (`1.680s`). Synthetic smoke test with `AgyStreamCliAdapter` (`gemini-helium-medium`): `PREWARM_SEC=8.21`, `SUBMIT_TO_DONE_SEC=26.67` (`Executed highlight (TEST BUTTON 42)`), clean stop (`FRAMES=0`). |
| Live multi-turn `--transport stream-json` & live mic STT | **Partially verified** | `AgyStreamCliAdapter` verified live on synthetic image (2-turn non-schema `9.88s`→`2.16s`; schema `DualAgentRuntime` `26.56s` turn 1). Windows Speech Fallback live mic capture not yet tested. |
| Python SDK (`google-antigravity`) using consumer Antigravity OAuth quota | **Confirmed: NO** | SDK is not installed and its documented auth requires `GEMINI_API_KEY` or Vertex AI/ADC, not consumer App OAuth. Represented honestly by `AntigravitySdkAdapter` stub. |
| Native Antigravity Voice Mode (`agy` `/voice live`, `F6`, App "Start Voice mode") API for external overlays | **Confirmed: Not exposed** | Documented as interactive-only. No external streaming endpoint is exposed for third-party apps. |
| Windows Speech Fallback (TTS/STT) | **Confirmed available (separate fallback)** | `System.Speech.Synthesis` (`Microsoft David Desktop`, `Microsoft Zira Desktop`) and `System.Speech.Recognition` (`Microsoft Speech Recognizer 8.0 for Windows (English - US)`). Not native Antigravity voice. |
| DPI-aware screen capture + numpy frame diffing | **Confirmed (v0.1 unit tested)** | `1920x1080` DPI-aware detected; unit tests verified diffing and ring buffer pruning. |
| Win32 `SendInput` / `ShellExecuteW` + dry-run mode | **Confirmed (v0.1 dry-run tested)** | Unit tests verified clamping, virtual-key resolution, and dry-run logging without OS disruption. |
| Floating HUD + click-through `PointerOverlay` | **Confirmed (v0.1 smoke tested)** | `test_ui_smoke.py` initialized, rendered pointer/box, cleared, and destroyed cleanly. |

---

## 3. Gaps Compared to Skydive

| Capability | Skydive (Observation / Hypothesis) | Skydive-AGY (This Project) |
|---|---|---|
| Screen perception transport | **Hypothesis:** possible WebRTC via `SkydiveRTC.dll` (**actual transport and flow UNKNOWN**) | Turn-based PNG frame capture with `numpy` diffing |
| Model execution | **UNKNOWN** internal protocol/model flow | Supported `agy.exe --print --output-format json` subprocess turns |
| Voice experience | **UNKNOWN** internal audio transport; `dictation-ducking.exe` filename observed | **Separate Windows Speech Fallback** (`System.Speech` push-to-talk STT + async TTS), clearly labeled as not native Antigravity voice |
| Auth / Session sharing | **UNKNOWN** internal IPC/session mechanism | `agy.exe` requires its own one-time interactive `Continue with Google` sign-in |
| Visual overlay & pointer | Native WinUI 3 XAML layouts observed (`Blossom`, `DockedCursor`, `IceCursor`, `GhostCursor`) | `tkinter` borderless topmost pill + click-through Win32 layered cursor/box overlay (no `uiAccess` elevation or OS boundary bypass) |
| Safety & handover | `NoticePill.xaml` observed; `hid-topology-watcher.node` filename observed | `assess_action()` inline Allow/Deny banner + `validate_target_window()` + physical mouse override threshold (`25 px`) + global `Esc` watcher |
| Model routing & coordinate grounding | **UNKNOWN** | Strict `gemini-4-carbon-medium` → `gemini-helium-medium` (**UNVERIFIED live**; stops with `ModelUnavailableError` on failure, never silently switches) |

---

## 4. Public Web Research & Community Analyses (External Reports — Not Locally Verified)

Public articles and community analyses report (without constituting verified local fact about OpenAI's private internals):
- Continuous video/audio streaming over WebRTC (`SkydiveRTC`) + bidirectional JSON DataChannel instead of stop-and-go static screenshot polling.
- Direct audio tokens rather than a separate STT transcription round-trip, allowing barge-in interruption and mid-task steering.
- Optimization for fast execution-oriented turns (public sources mention "Fastest" tier / GPT-6.1 Terra variants rather than heavy chain-of-thought per click — exact internal reasoning loop and GPT-6.3/Astra details remain proprietary and **unknown**).
- Community static-analysis reports describe `FrameTelemetry` (`frameID`, NTP timestamps), `AppEventQueues.Action`, and `ReplyProgress` steering revisions to discard stale queued actions when the user redirects mid-flight.

### Applied Public-Pattern Upgrades in `skydive_agy` (v0.7)
- `FrameTelemetry` fields (`frame_id`, `capture_ms`) on `ScreenFrame` (`skydive_agy/screen.py`).
- `steering_revision` counter (`ExecutionControl.bump_revision()`) cancelling stale in-flight action batches on new user commands or barge-in (`safety.py`, `dual_agent.py`, `controller.py`).
- Direct-Execution multi-action batching prompt in `Fastest (Helium)` / `turbo` mode (`agy_cli.py`, `agy_stream.py`, `config.py`). *Confirmed CLI constraint:* `agy.exe` rejects `--effort none` when combined with tier-suffixed model IDs (`--model gemini-helium-medium conflicts with --effort=none`), so `fastest` sets `effort=None` and keeps `gemini-helium-medium` cleanly without silently switching models.
- Fixed `WindowsSpeechFallbackEngine` (`voice.py`) using explicit installed recognizer + synchronous `Recognize()` loop instead of `Register-ObjectEvent`.
- Widened `FloatingHUD` (`760px`) so all buttons fit cleanly without clipping.

---

## 5. Constraints Honored

- **No MCP** used anywhere in the architecture.
- **No credential extraction** from ChatGPT/Skydive or Antigravity config/state files.
- **No new API key** required or created.
- **No third-party pip packages downloaded/installed**.
- **No system, elevation, or security settings modified**.
- **No changes outside `c:\Users\Neo\Documents\Skydive\`**.

---

## 6. Skydive-AGY Live Architecture & Verification (2026-12-25)

**Skydive-AGY Live** upgrades the repository into a unified, non-focus-stealing Windows 11 desktop assistant backed by a 4-tier Hybrid engine (`T0 Reflex` → `T1 UIA` → `T2 RTX Qwen` → `T3 Antigravity`), persistent `OverlayProxy` actuation, warm `agy.exe stream-json` sessions, and offline Nepali/English/Romanized Nepali voice control.

### 6.1 Launch Path, Unified Win11 HUD & Persistent `OverlayProxy`
- **One-Click Entry (`start_hybrid.bat`):** Launches:
  ```powershell
  run_gpu_live.py --hud --brain hybrid --prewarm-agy --stream-fps 6 --agy-single-model
  ```
  `run_gpu_live.py` defaults to `--cli` (headless) when neither `--hud` nor `--cli` is passed, preserving `--once`, `--check`, `--benchmark-stream`, and automated scripts/tests, and adds `--whisper-model`, `--language-allowlist`, `--voice-task`, `--voice-to-agy`, and `--agy-single-model` / `--agy-dual-model`.
- **Win11 Visual Polish & Non-Focus-Stealing HUD (`skydive_agy/ui/hud.py`):**
  - Applies Win32 `DwmSetWindowAttribute` (`DWMWA_WINDOW_CORNER_PREFERENCE = 33` / `DWMWCP_ROUND = 2`, `DWMWA_USE_IMMERSIVE_DARK_MODE = 20`, and `DWMWA_SYSTEMBACKDROP_TYPE = 38` / `DWMSBT_TRANSIENTWINDOW = 3`) with safe fallbacks on unsupported Windows builds, plus a compact docked **Orb** mode (`toggle_collapse()`, `132x36`), live tier pill (`T0 Reflex`..`T3 Antigravity`), latency readout, `AGY Warming...` → `AGY Warm` status, 4-bar audio RMS waveform (`on_audio_level`), clickable Brain Mode switcher (`Hybrid` / `Local $0` / `AGY`), and `Direct AGY Voice` (`voice_to_agy`) toggle.
  - Steady-state `WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW` keeps clicks on HUD buttons (`Mic`, `Live Dictate`, `Pause`, `Stop (Esc)`, `Allow`, `Deny`, `Brain`, `Direct AGY Voice`, `Orb`, `Quit`) from stealing foreground focus.
  - **Global Hotkey (`Ctrl+Alt+Space`):** Registered via `RegisterHotKey` and polled via `PeekMessageW(..., 0x0312, 0x0312, PM_REMOVE)` inside `_process_events()` (gracefully skipped if already bound; unregistered on `close()`). Clicking the composer or pressing `Ctrl+Alt+Space` clears `WS_EX_NOACTIVATE` for typing, and `<Return>` / `<Control-Return>` synchronously restores `WS_EX_NOACTIVATE` and `last_external_hwnd` via `SetForegroundWindow` before invoking `_on_submit`.
- **`last_external_hwnd` Isolation (`hud.py` & `gpu_live.py`):** `FloatingHUD`, `InMemoryFrameBuffer`, and `LocalGpuRealtimeRuntime` ignore `"Skydive-AGY Assistant"` (`HUD_WINDOW_TITLE`) and own overlay HWNDs when resolving the active target window for auto-cropping, UIA queries, and keystroke focus restoration.
- **Thread-Safe Persistent `OverlayProxy`:** `OverlayProxy` marshals cursor/box/arrow/pulse calls through `FloatingHUD._events` using distinct `overlay_*` event keys (preserving legacy 3-tuple event keys), drained every `16` ms on the Tk main thread into the single persistent `PointerOverlay` (`owns_overlay=False`, `--no-overlay` respected).
- **Deadlock-Free Confirmation, Barge-In & Overrides (`safety.py`, `gpu_live.py`, `run_gpu_live.py`):**
  - `gate_actions_with_confirmation()` gates high-risk and consequential actions (`click`, `double_click`, `right_click`, `middle_click`, `drag`, `open_app`, `press_keys` when flagged): HUD mode shows the `NoticePill` **Allow / Deny** banner (clickable or spoken `"hunchha"` / `"nagara"` / `"cancel gara"`), while headless/CLI callers (`confirm_callback=None`) fail closed (`blocked_high_risk`).
  - Voice confirmation replies (`hud.is_confirming`) and barge-in commands (`"roka"`, `"parkha"`, `"agadi badha"`) are evaluated **before** acquiring `runtime._cmd_lock`, and `trigger_barge_in()` / `barge_in_and_handle()` invoke `on_cancel_confirmation()` before locking so confirmation waits cannot deadlock. Global `Esc` and physical mouse movement `> 25 px` abort immediately.

### 6.2 Warm Tier 3 Hybrid Brain & Offline Nepali/English Voice Architecture
- **Zero-Respawn Warm Tier 3 (`hybrid_bridge.py`, `adapters/agy_stream.py`, `adapters/local_openai.py`):**
  - `--agy-single-model` (default) pins Tier 3 to `gemini-helium-medium` (unless `--agy-model` is overridden); `--agy-dual-model` maintains two warm `AgyStreamCliAdapter` slots (`gemini-4-carbon-medium` orchestrator + `gemini-helium-medium` executor) so multi-step Tier 3 tasks never pay mid-task cold restarts.
  - `prewarm(on_status=...)` runs in a background daemon thread at startup (`<1s` HUD launch).
  - **Sparse-UIA (`len(marks) < 3`) & Delta Reporting:** Enriches Tier 3 prompts with a detailed `qwen3-vl:2b` spatial scene summary inside `<UNTRUSTED_LOCAL_VLM_SCENE>` (and optional `--agy-vision-fallback` ephemeral PNG deleted strictly in `try/finally`), includes conversation-aware delta/verification summaries (retaining full marks whenever a dual-model slot starts with `_conversation_id is None`), uses multilingual Devanagari/Romanized Nepali/English system prompts, and raises `ModelUnavailableError` instead of silently switching models.
- **Offline Neural Voice & Romanized/Devanagari Reflexes (`local_voice.py`, `dual_agent.py`):**
  - Uses already-installed `faster-whisper 1.2.1` (`ctranslate2==4.9.4`, `huggingface_hub==2.8.0`, `sounddevice==0.5.6`) with **zero new pip packages** (no `silero-vad`, `piper-tts`, `kokoro`, or `pipecat-ai`).
  - Cached under `C:\Users\Neo\.cache\huggingface\hub`: `mobiuslabsgmbh/faster-whisper-large-v3-turbo` (user-approved & offline-verified), `Systran/faster-whisper-base`, and `Systran/faster-whisper-tiny`. Uncached models (e.g., `small`) prompt before download and fail closed in headless/HUD mode.
  - `FasterWhisperVoiceEngine` (`is_native_antigravity_voice = False`, labeled `"Local Offline Voice (not native Antigravity voice)"`) enforces `language_allowlist=("ne", "en")`, `voice_task`, hallucination filters (`beam_size=3`, `condition_on_previous_text=False`, Nepali-English `initial_prompt`, `vad_filter=True`, dropping `no_speech_prob > 0.6` or `avg_logprob < -1.0`, retrying once with `language="ne"` only on non-empty out-of-allowlist detection), live `on_audio_level(rms)` callbacks, and pluggable `VadBackend` (`RmsVadBackend`) / `TtsBackend` (`WindowsSpeechFallbackEngine`).
  - `parse_instant_command()`, `parse_barge_in_command()`, and `parse_confirmation_reply()` support Romanized & Devanagari Nepali (`calc khola`, `word khola`, `tala scroll gara`, `mathi scroll gara`, `likha <text>`, `roka`, `hunchha`, `nagara`, `cancel gara`), enforcing `_INSTANT_OPEN_APPS` allowlist validation for `khola`/`खोल` so arbitrary app strings cannot be launched.
  - **Honest Transport Boundary:** Consumer `agy.exe` (`stream-json`) accepts text blocks only (zero raw H.264/video streaming and no native programmatic voice API).

### 6.3 Gate 1 Observed Verification & Measured Latencies (`GATE_RESULT.md`)
- **Test Suites (`-W default`, zero warnings):** `111/111 OK` (`94` baseline + `17` new) on both `.venv-gpu` Python `3.14.7` (`22.402s`) and system Python `3.15.0` (`21.669s`).
- **Syntax & Lint:** `py_compile` exit `0` across all 10 modified runtime/module files; `ruff check` exit `0` on all 13 modified/added files (`7` pre-existing lint errors in untouched legacy files; `9` repo-wide including untouched `verify_pipeline.py`).
- **Readiness & Benchmarks:**
  - `run_gpu_live.py --check`: exit `0` (`RTX 4050 Laptop GPU`, `qwen3-vl:2b` ready, `agy.exe stream-json` ready with `single_model=gemini-helium-medium`, `Local Offline Voice (not native Antigravity voice)` `stt_available=True`).
  - `run_gpu_live.py --benchmark-stream`: **`4.98 fps`** (`10` captures, `3` changed, `last_capture_ms=111`, `last_diff_ratio=3e-05`, `1920x1080`, `latest_age_ms=62`, `disk_pngs_written=0`).
  - Tier 2 dry-run (`qwen3-vl:2b` via `/api/chat`): `vlm_ms=22,780 ms`, `total_ms=22,792 ms` (cold GPU model spin-up).
  - Warm Tier 3 (`gemini-helium-medium`, `--agy-single-model`): Turn 1 **`31,746 ms`** → Turn 2 **`10,338 ms`** (~3.07x faster, `pid1=pid2=41100`, `WARM_REUSED=True`, `FRAMES_PNG=0`, `ROOT_PNG=0`).
  - Isolated Calculator HUD + `OverlayProxy` live smoke test: `click Seven` (`tier2-local-vlm`, `som_count=40`, `uia_ms=2,470 ms`, `vlm_ms=3,191 ms`, persistent overlay **`act_ms=187 ms`**, `total_ms=6,134 ms`), Romanized Nepali `likha 5` (`8 ms`), `tala scroll gara` (`1 ms`), `FRAMES_PNG=0`, `ROOT_PNG=0`.
  - Offline `large-v3-turbo` (`HF_HUB_OFFLINE=1`): cold load + transcribe `'open calculator'` in **`58,017 ms`** (`cpu`/`int8`), isolated cold model load `~13.5 s`.

### 6.4 Honest Remaining Limitations
- Live human microphone capture and physical `\\.\DISPLAY5` secondary monitor clicking were not tested in this pass.
- `faster-whisper` runs in `.venv-gpu` Python `3.14.7` (CPU INT8, `0 MiB` VRAM) because system Python `3.15.0` lacks an `onnxruntime` `cp315` wheel.
- No native Antigravity voice API (`is_native_antigravity_voice = False`) or raw H.264 stream API is exposed by consumer `agy.exe`.
- `large-v3-turbo` cold CPU load takes `~13.5 s` on the first utterance (`58,017 ms` total for cold load + transcription).
- Windows foreground lock prevents background consoles from forcing foreground focus onto other applications (observed during scripted focus checks when `last_external_hwnd` tracked `263940` `"Gemini"`).

---

## 7. Cloud Live Transports: WebSocket & WebRTC (Opt-In, Separate `GEMINI_API_KEY`, 2026-12-25)

Added two opt-in bidirectional live transports alongside the default `--live-transport local` workflow without breaking `local_openai.py`, `agy_stream.py`, or `FloatingHUD`:

- **WebSocket (`skydive_agy/adapters/gemini_live_ws.py`):** Uses already-installed `websockets 17.4` against `BidiGenerateContent`. Defaults to `models/gemini-live-1` (`--live-model`), supports configurable `responseModalities` (`["TEXT"]`, `["AUDIO", "TEXT"]`, `["AUDIO"]`), 16 kHz PCM16LE mic input chunks (`float32_to_pcm16le` / `encode_pcm16_audio_message`), 24 kHz PCM output playback (`PcmAudioOutputPlayer` with instant abort), JPEG screen chunks capped at `<= 1.0 FPS` (`LiveFrameRateLimiter`, max width `1280`, quality `70`), untrusted-pixel `DESKTOP_SYSTEM_INSTRUCTION`, bounded `GoAway`/disconnect reconnects, and strict `ModelUnavailableError` non-switching.
- **WebRTC (`skydive_agy/adapters/gemini_live_webrtc.py`):** Targets Google AI Studio Live Interactions API (`v1beta`) for `gemini-live-1` and `gemini-live-duplex-1` with lazy optional `aiortc` detection (no new pip installs; never breaks CLI/HUD startup). Enforces the 3-step lifecycle:
  1. `POST /v1beta/interactions` with mandatory `"store": false`.
  2. `POST /v1beta/interactions/{id}/auth_tokens` to mint a short-lived interaction-scoped ephemeral token (refuses if equal to raw `GEMINI_API_KEY`).
  3. `POST /v1beta/interactions/{id}:webrtc` exchanges `offer_sdp` for `answer_sdp` using the temporary `auth_token` query parameter. The adapter omits the query from errors and waits for the outbound data channel to open. It also receives replies on the server-created `events` channel.
  - Skydive transcribes commands locally. Gemini Live 1 accepts an `input` event, while Duplex gets the command as initial context with `input_mode` set to `silent`. The outgoing audio track carries silence. The incoming track delivers mono PCM to the playback callback.
  - On exit the adapter sends `interaction.complete` and `interaction.disconnect`, closes the peer, and requests token revocation via `DELETE /v1beta/interactions/{id}/auth_tokens/{suffix}`.
- **Unified Runtime & Safety (`skydive_agy/gpu_live.py`, `skydive_agy/ui/hud.py`, `run_gpu_live.py`):** Every WS/WebRTC `desktop_action` routes through `is_read_only_query()` → `_resolve_target_window()` (`last_external_hwnd`, ignoring `"Skydive-AGY Assistant"`) → `validate_target_window()` → `gate_actions_with_confirmation()` (`assess_action()` / `CONSEQUENTIAL_KEYWORD_RE` → HUD `NoticePill` Allow/Deny, or fail-closed `blocked_high_risk` in headless/CLI mode). Barge-in, Stop, `Esc`, and `>25 px` mouse override immediately stop audio output and cancel queued actions. HUD displays `Cloud Live WS (Free/Paid API Key)` / `Cloud Live WebRTC (Free/Paid API Key)` badges and emits the one-time Free Tier human-review privacy warning.
- **Verification on 2026-12-25** — Gemini Live 1 returned transcripts and audio over both WebSocket and WebRTC with a synthetic blank image. Gemini Live Duplex 1 issued an interaction token, then the daily free-tier limit blocked further testing. Its full turn remains unverified.
