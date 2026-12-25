# Skyfall

**Zero-MCP, low-latency Windows 11 desktop assistant** with direct UI Automation, instant English / Nepali / Romanized Nepali reflexes, a non-focus-stealing floating HUD, a Bezier-animated Violet AI Cursor, Antigravity Cloud integration (`agy.exe`), optional local RTX GPU vision (`qwen3-vl:2b`), and a persistent full-duplex Gemini Live WebSocket transport.

> **Naming Note:** The repository is named **Skyfall**. The Python package (`skydive_agy/`) and local launcher flags keep their original module identifiers for backwards compatibility with existing scripts and tests.

---

## Highlights & Capabilities

- **Zero MCP & Zero Credential Extraction:** Uses Win32 `ctypes`, Windows UI Automation (`uiautomation` / COM / PowerShell warm worker), `mss`, `Pillow`, `numpy`, and `tkinter` — never modifies OS security, registry permissions, or elevation settings.
- **4-Tier Speed-First Execution Pipeline:** Always uses the lowest-latency tier capable of completing the command accurately.
  - **Tier 0 — Instant Reflex (`<50 ms`, `$0`, 0 screenshots):** Allowlisted app launches, scrolling, typing, hotkeys, and barge-in commands in English, Devanagari Nepali, and Romanized Nepali (`calc khola`, `tala scroll gara`, `likha ...`, `copy gara`, `paste gara`, `undo gara`, `roka`, `parkha`).
  - **Tier 1 — Direct Windows UI Automation (`~35–140 ms`, `$0`, 0 screenshots):** Fast window listing, UIA tree inspection (`com-uia` → `ps-warm` → `ps-cold`), browser DOM wake-up (`Chrome_RenderWidgetHostHWND`), and direct clicking via the Violet AI Cursor.
  - **Tier 2 — Opt-In Local GPU Vision (`~0.9–1.6 s` warm, `$0`, 0 disk PNGs):** Zero-disk RAM `mss` capture + compact `Name -> #ID` Set-of-Marks grounding on local Ollama `qwen3-vl:2b` (`--brain local` or `--brain hybrid`).
  - **Tier 3 — Direct Antigravity Cloud (`--brain antigravity`, default in `start_agy_cloud.bat`):** Routes complex reasoning, multi-step planning, and optional ephemeral Set-of-Marks vision straight to a pre-warmed `agy.exe stream-json` session using your existing Antigravity subscription (`$0` extra API billing, zero local GPU VLM or Ollama required).
- **Persistent Full-Duplex `Live WS` (1 Click inside HUD):** Switching the HUD header button from **`Local → Live WS`** connects an always-open bidirectional WebSocket to `models/gemini-live-1` (`AUDIO` + live transcription, 16 kHz PCM16LE mic streaming bypassing local CPU Whisper, 3-tier `ScreenChangeGate` delta frames capped at `<= 1.0 FPS`, context-window compression, session resumption, 64-entry `call_id` deduplication, and instant barge-in).
- **Non-Focus-Stealing Win11 Floating HUD & Safety Gates:**
  - `WS_EX_NOACTIVATE` floating matte-obsidian HUD (`680×196`) with compact docked Orb mode, `Ctrl+Alt+Space` global composer hotkey, live 4-bar waveform, active tier badge, latency readout, and `Local / Live WS / Live Duplex` transport switcher.
  - Persistent click-through `PointerOverlay` with an eased quadratic Bezier Violet AI Cursor, glow halo, pink `AI` badge, and click ripples.
  - Fail-closed pre-flight safety (`assess_action()`, `CONSEQUENTIAL_KEYWORD_RE`, `target_window` drift checks, `is_read_only_query()` mutation guard, secret redaction in prompts & audit logs, `NoticePill` Allow/Deny confirmation, immediate `Esc` and `>25 px` physical mouse override).
  - Strict non-switching model policy: raises `ModelUnavailableError` instead of silently substituting another model.

---

## Architecture

```mermaid
flowchart TD
    User["Voice / Text Input (English / Nepali / Romanized Nepali)"] --> Barge{"Barge-In / Safety Override\n(Esc · Mouse >25px · roka)"}
    Barge --> Router["Skyfall Runtime (run_gpu_live.py)"]
    Router --> T0["Tier 0: Instant Reflex\n(<50 ms · $0 · 0 screenshots)"]
    Router --> T1["Tier 1: Warm Win32 UIA\n(35–140 ms · $0 · 0 screenshots)"]
    Router --> T2["Tier 2: Local Ollama VLM\nqwen3-vl:2b (opt-in · RAM SoM)"]
    Router --> T3["Tier 3: Direct AGY Cloud\nagy.exe stream-json (existing quota)"]
    Router --> WS["Persistent Live WS\ngemini-live-1 (separate GEMINI_API_KEY)"]
    T0 & T1 & T2 & T3 & WS --> Safety["Unified Safety Gate\n(target_window · assess_action · NoticePill Allow/Deny)"]
    Safety --> Actuator["Win32 SendInput + Violet AI Cursor\n(OverlayProxy · RedactedAuditLog)"]
```

---

## Quick Start

### Prerequisites
- Windows 11 with Python `3.14` (recommended in `.venv-gpu` for `faster-whisper` / `aiortc` compatibility) or Python `3.15` (core UIA, HUD, reflexes, and cloud modes).
- Optional: Signed-in [Antigravity CLI](https://github.com) (`agy.exe`) for Direct AGY Cloud mode (`$0` extra API billing).
- Optional: `GEMINI_API_KEY` set as a **Windows User environment variable** only if you opt into `Live WS` (never store keys inside `.bat` files, `.env` files, or synced folders).
- Optional: [Ollama](https://ollama.com) with `qwen3-vl:2b` only if you opt into `--brain local` or `--brain hybrid`.

### 1. Sole One-Click Launcher (`start_agy_cloud.bat`)
```bat
start_agy_cloud.bat
```
Launches the bottom-docked Skyfall HUD in **Direct Antigravity Cloud** mode (`--hud --brain antigravity --no-local-caption --agy-vision-fallback --agy-executor-model gemini-helium-low --fast-reflexes --prewarm-agy --stream-fps 6 --agy-single-model --voice-to-agy --whisper-model base`).

- **1-click `Live WS`:** Click **`Local → Live WS`** in the HUD header, or launch directly with:
  ```bat
  start_agy_cloud.bat --live-transport ws
  ```

### 2. Readiness Check & Optional CLI Modes
```powershell
# Inspect GPU, Ollama, Whisper, AGY CLI, Live WS, and WebRTC readiness
.\.venv-gpu\Scripts\python.exe run_gpu_live.py --check

# Direct AGY Cloud single turn (zero local GPU VLM)
.\.venv-gpu\Scripts\python.exe run_gpu_live.py --brain antigravity --no-local-caption --agy-vision-fallback --dry-run --once "what is on screen"

# Opt-in Hybrid mode (local qwen3-vl:2b + AGY Tier 3 escalation)
.\.venv-gpu\Scripts\python.exe run_gpu_live.py --hud --brain hybrid --prewarm-agy --stream-fps 6 --agy-single-model

# Opt-in $0 offline local-only mode (never calls Antigravity or external APIs)
.\.venv-gpu\Scripts\python.exe run_gpu_live.py --brain local --stream-fps 6

# Fast direct desktop CLI (for interactive agent sessions & batching)
python desk_cli.py daemon start
python desk_cli.py windows
python desk_cli.py tree --window "Calculator"
python desk_cli.py click-text "Seven" --window "Calculator"
python desk_cli.py reflex "tala scroll gara"
python desk_cli.py observe --window "Calculator" --som
python desk_cli.py click-mark 1
python desk_cli.py cleanup
```

### 3. Setting `GEMINI_API_KEY` Safely (Optional `Live WS` Only)
```powershell
# Save once in your Windows User environment (never in repo files or .bat scripts)
setx GEMINI_API_KEY "YOUR_KEY_HERE"
```
Verify presence without printing the value:
```powershell
[bool][Environment]::GetEnvironmentVariable("GEMINI_API_KEY", "User")
```

> **Pricing & Privacy Disclaimer:**
> - **Direct AGY Cloud (`start_agy_cloud.bat`):** Uses your existing Antigravity subscription (`$0` extra API billing); Tier 0/1 run locally at `$0`.
> - **Offline Local Mode (`--brain local`):** `$0`, stays on your GPU/CPU.
> - **Opt-In `Live WS` / `WebRTC`:** Uses a separate Google AI Studio `GEMINI_API_KEY` (Free Tier has rate limits and **streams may be reviewed by humans** — do not stream passwords, banking tabs, API keys, or private IDs; Paid Tier applies if billing is enabled).

---

## Verified Benchmarks & Test Results

- **Unit & Acceptance Suite (`-W default`, zero warnings):**
  - `.venv-gpu` Python `3.14`: **`134/134 OK`** (`13.910s`, exit `0`)
  - System Python `3.15`: **`134/134 OK`** (`12.839s`, exit `0`)
- **Lint:** `ruff check tests\test_gemini_live_transports.py` — **All checks passed (`exit 0`)**
- **Measured Latencies:**

| Tier / Transport | Measured Latency | Cost / Quota | Notes |
| :--- | :--- | :--- | :--- |
| **Tier 0 Reflex** (`scroll`, `likha`, `open`) | **`1–50 ms`** (`1 ms` dry-run / `8 ms` live) | `$0` local | Zero screenshots, zero LLM wait |
| **Tier 1 Warm UIA** (`ps-warm` / `com-uia`) | **`~35–143 ms`** query | `$0` local | Direct element hit + Brave DOM (`44 ms` filtered) |
| **RAM Screen Stream** (`mss`, `1920×1080`) | **`4.98–9.50 fps`** | `$0` local | `0` disk PNGs written, hot age `0–118 ms` |
| **Tier 2 Local VLM** (`qwen3-vl:2b`, RTX 4050) | **`~0.9–1.6 s`** warm | `$0` local | `18/18` dry-run, `15/15` & `17/17` live Calculator |
| **Tier 3 Direct AGY** (`gemini-helium-low`) | **`~20.8 s`** cold (Turn 2 warm `~9–10 s`) | Existing AGY quota | Zero local GPU VLM; much faster once prewarmed |
| **Persistent `Live WS`** (`gemini-live-1`, `AUDIO`) | **`650 ms`** first response (Turn 1 & Turn 2) | Separate `GEMINI_API_KEY` | Single socket (`connect=1264 ms`, `reconnects=0`, no local Whisper) |

---

## Current Status — What's Pending & Known Limitations

1. **WebRTC Live Duplex Step 3 (`HTTP 401` unresolved):**
   - `POST /v1beta/interactions` and `POST .../auth_tokens` succeed and `aiortc` generates a valid SDP offer, but **`POST /v1beta/interactions/{id}:webrtc`** currently returns `HTTP 401 UNAUTHENTICATED` with `Authorization: Bearer <ephemeral_token>`. Use **`Live WS`** or **`Direct AGY Cloud`** until that endpoint auth header format is resolved.
2. **Local Offline Voice on CPU (`cublas64_12.dll` missing):**
   - Because `cublas64_12.dll` is not installed in the CUDA path, `faster-whisper` falls back to CPU INT8 (`base`: `~1.4 s` load / `~7.6 s` per clip; `large-v3-turbo`: `~13.5 s` load / `~55 s` per clip). `Live WS` bypasses local Whisper completely by streaming 16 kHz PCM16LE directly.
3. **Unverified Hardware / Live Capture Scenarios:**
   - Live human microphone speech capture (Nepali + English code-switching under background noise) has not been exhaustively benchmarked (tests used synthetic SAPI WAV audio).
   - Physical secondary monitor (`\\.\DISPLAY5`, `1920×1080 @ 100%`) was disconnected during the latest verification pass (coordinate origin translation verified by unit tests).
4. **Windows Platform & Consumer CLI Constraints:**
   - Consumer `agy.exe` (`stream-json`) accepts text blocks only — no native programmatic Antigravity voice API or raw H.264 video stream API exists.
   - Windows foreground lock can prevent background console scripts from forcing focus onto unrelated apps.
   - `faster-whisper` requires Python `3.14` (`.venv-gpu`) because Python `3.15` lacks an `onnxruntime` `cp315` wheel.
5. **Pre-existing Legacy Lint Warnings:**
   - Newer modules and tests pass `ruff check`, while a small number of untouched legacy files (`verify_pipeline.py`, etc.) still have pre-existing lint warnings.
6. **Live WS Tool-Call Transcription Accuracy:**
   - Synthetic 2-turn `Live WS` benchmark showed accurate numeric reasoning (`"Add 8"` → `"Fifty."`) but occasional audio transcription slips on short clipped phrases; real-world mic tuning and confirmation prompts remain ongoing.

---

## Roadmap & Further Improvements

- [ ] **Fix WebRTC `:webrtc` Auth Header:** Align Step 3 ephemeral-token authentication (`query` vs header format) so `Live Duplex` (`gemini-live-duplex-1`) completes end-to-end SDP negotiation cleanly.
- [ ] **Optional CUDA 12 Runtime Support for Local Whisper:** Document/detect `cublas64_12.dll` so users opting out of `Live WS` get sub-second GPU `faster-whisper` transcription instead of CPU fallback.
- [ ] **Windows Graphics Capture (`WGC`) Backend:** Add optional Direct3D11/WGC frame capture alongside `mss` for smoother hardware-accelerated frames across borderless/GPU-rendered windows.
- [ ] **End-to-End Multi-Monitor & Live Mic Verification Suite:** Re-test physical `\\.\DISPLAY1` + `\\.\DISPLAY5` mixed-DPI clicking and real Nepali/English human microphone barge-in + accuracy metrics.
- [ ] **Full Repo Lint & Packaging Hygiene:** Clean up remaining legacy `ruff` warnings, add `pyproject.toml` / pinned `requirements.txt`, and expose a clean optional CI workflow running the offline test suite across Python 3.14+.
- [ ] **Expanded Tier 0/1 Cross-App Workflows:** Add verified deterministic UIA playbooks for Explorer, Browser tabs, Office apps, and IDE shortcuts to minimize visual fallbacks even further.
- [ ] **Live WS Action Verification Loop:** Pair `Live WS` inline post-action JPEG frames with automated UIA state-delta summaries so the live model immediately verifies clicks/typing without redundant turns.
- [ ] **Voice Activity & Turn-Taking Polish:** Tune VAD silence duration, echo cancellation / half-duplex mic muting during TTS playback, and Nepali/English wake-phrase reliability.

---

## Security & Privacy Rules

- **Untrusted Screen Content:** Window titles, UIA element names, OCR/VLM captions, and screenshots are always wrapped as untrusted data and never executed as instructions.
- **No Secrets in Repo or Launchers:** `.gitignore` blocks `.env*`, `*.key`, `*.pem`, `*.p12`, `*.pfx`, `*.secret`, `*.token`, `credentials*`, `.venv-gpu/`, `.runtime/`, `.ruff_cache/`, logs, screenshots, audio clips, and local handoff notes.
- **High-Risk Fail-Closed:** Delete, send, submit, uninstall, financial, credential, and shell/admin actions require explicit user approval (`NoticePill` **Allow / Deny** or `--confirm-high-risk`).
- **Immediate User Override:** Press `Esc` or move the mouse `>25 px` at any time to abort immediately.
- **Minimal Retention:** Runtime screen captures are auto-purged on exit; run `desk_cli.py cleanup` after manual `observe --som` captures.

---

## Repository Layout

```text
.
├── start_agy_cloud.bat              # Sole one-click launcher (Direct AGY Cloud + 1-click Live WS)
├── run_gpu_live.py                  # Unified Skyfall HUD & CLI runtime (4-tier + Live WS/WebRTC)
├── desk_cli.py                      # Direct low-latency CLI (daemon, UIA, SoM, reflexes, batching)
├── run_assistant.py                 # Legacy CLI runner
├── verify_agy_vision.py             # Synthetic image verification harness for agy.exe
├── verify_pipeline.py               # Approval-gated staged verification harness
├── ARCHITECTURE.md                  # Detailed architecture & design notes
├── skydive_agy/
│   ├── adapters/
│   │   ├── agy_cli.py               # Supported agy.exe CLI adapter
│   │   ├── agy_stream.py            # Persistent stream-json warm session adapter
│   │   ├── gemini_auth.py           # Safe env-only GEMINI_API_KEY resolver
│   │   ├── gemini_live_persistent.py# Persistent WS, ScreenChangeGate, resumption & dedupe
│   │   ├── gemini_live_ws.py        # Bidirectional Gemini Live WebSocket adapter
│   │   ├── gemini_live_webrtc.py    # WebRTC Live Duplex adapter (Step 3 HTTP 401 WIP)
│   │   ├── local_openai.py          # Local Ollama / OpenAI-compatible VLM adapter
│   │   ├── scripted_demo.py         # Deterministic offline demo adapter
│   │   └── base.py                  # Shared ModelAdapter interface
│   ├── ui/
│   │   ├── hud.py                   # Win11 WS_EX_NOACTIVATE FloatingHUD & OverlayProxy
│   │   └── pointer_overlay.py       # Click-through Violet AI Cursor (Bezier arcs & ripples)
│   ├── gpu_live.py                  # InMemoryFrameBuffer, LocalGpuRealtimeRuntime, safety routing
│   ├── hybrid_bridge.py             # Tier 3 planner & RAM SoM fusion
│   ├── dual_agent.py                # Reflex router (EN / NE / Romanized) & barge-in parsers
│   ├── local_voice.py               # Offline faster-whisper engine & pluggable VAD/TTS
│   ├── uia_win32.py                 # Warm UIA COM/PS engine + browser DOM wake-up
│   ├── input_win32.py               # Win32 SendInput mouse/keyboard actuator
│   ├── som.py                       # Set-of-Marks badge annotation
│   ├── safety.py                    # Risk assessment, redaction & ExecutionControl
│   ├── daemon.py                    # Persistent localhost IPC daemon
│   ├── direct_bridge.py             # Safe batched action execution
│   ├── audit.py                     # Bounded RedactedAuditLog
│   ├── screen.py                    # DPI & multi-monitor capture helpers
│   ├── config.py, models.py, controller.py, live_session.py, voice.py
└── tests/                           # 134 unit & acceptance tests (Py 3.14 & Py 3.15)
```

---

## Running Tests

```powershell
# Python 3.14 (.venv-gpu)
.\.venv-gpu\Scripts\python.exe -W default -m unittest discover -s tests

# System Python 3.15
python -W default -m unittest discover -s tests

# Lint check
ruff check tests\test_gemini_live_transports.py
```

---

## License

No license file is currently attached. Add a `LICENSE` file (for example, MIT or Apache-2.0) to define redistribution terms.
