# ASTER AI

**Stable release: V2.0.8 — Session Lifecycle Stability**

A fully offline, futuristic desktop AI assistant inspired by **JARVIS** and **Ultron**, engineered specifically for constrained local hardware:

- **CPU:** AMD Ryzen 5 5600H
- **GPU:** AMD Radeon RX 6500M (4 GB VRAM)
- **RAM:** 8 GB

ASTER AI runs against a local LM Studio server on loopback only. It keeps conversation history in SQLite, routes prompts across specialist local models, enforces a single large-model slot, and provides optional offline Windows speech synthesis and CPU-only speech-to-text.

## V2.0 Stable Highlights

- **Reasoning history persistence (V2.0.7):** Model-provided reasoning is stored separately in SQLite and restored into its collapsed reasoning panel when conversations are reopened. Reasoning remains separate from visible assistant text and is excluded from model context, summaries, semantic memory, and TTS.
- **Session lifecycle stability (V2.0.8):** Switching or creating conversations during active inference continues generation in the originating conversation. Responses and reasoning are saved only to that conversation, live partial output is restored when returning mid-generation, and destroyed or non-displayed widgets are never updated. A processing indicator marks the session currently generating. Cancellation, deletion, overlapping-request blocking, and shutdown remain safe.
- **Desktop experience:** Standard, Compact, and Immersive interface modes; ASTER, JARVIS, ULTRON, and MATRIX themes; an animated dot-matrix core with state-linked motion and optional microphone reactivity; live telemetry; performance diagnostics; and offline voice controls.

See `CHANGELOG.md` for the complete release history.

## Architecture

```mermaid
flowchart TD
    UI["PySide6 Desktop UI\n(Themes + Animated Core)"]
    MW["Background Workers\n(Discovery / Inference / Telemetry)"]
    ROUTER["Model Router\n(Auto Intent + Manual Override)"]
    LLM["LM Studio Client\n(localhost:1235 only, Single-LLM Slot)"]
    STORE["SQLite Storage\n(Conversations, Reasoning, Settings, Audit Log)"]
    MEM["Semantic Memory\n(SQLite + NumPy float32 Cosine Search)"]
    TOOLS["Safe Tool Registry\n(Allowlist + Explicit Approval Dialog)"]
    MON["Hardware Monitor\n(psutil + Windows GPU Counters)"]
    VOICE["Offline Voice Engine\n(Windows SAPI TTS + Optional STT)"]

    UI --> MW
    MW --> ROUTER
    MW --> MON
    MW --> VOICE
    ROUTER --> LLM
    MW --> STORE
    MW --> MEM
    MW --> TOOLS
    MEM --> LLM
    MEM --> STORE
    TOOLS --> STORE
    TOOLS --> MON
    TOOLS --> MEM
```

### Data and Execution Flow

1. **Model discovery:** On startup, `LMStudioClient` queries `http://localhost:1235/api/v1/models` (with fallbacks to `/api/v0/models` and `/v1/models`) to detect installed LLMs, embedding models, context limits, and live load state.
2. **Routing:** `ModelRouter` classifies each prompt (or respects a manually locked model) and maps it to the appropriate installed specialist model.
3. **Single-LLM protection:** Before loading a different large language model, any previously loaded large LLM is unloaded so the 4 GB VRAM and 8 GB RAM remain responsive. Models are loaded at **4096 tokens** context length by default.
4. **Shared context and semantic memory:** All models share the same SQLite conversation history (token-budgeted to fit the configured context window) plus relevant semantic memories retrieved via NumPy cosine similarity.
5. **Streaming and safe tool approval:** Responses stream token-by-token into the chat interface while the central AI core reacts (`REASONING` → `TRANSMITTING`). Any state-changing tool call pauses for explicit user approval before executing.

## Model Routing Roles

| Role | Target Model | Responsibility |
| --- | --- | --- |
| Primary Intelligence | `google/gemma-4-e2b` | General chat, planning, fallback |
| Math & Reasoning | `phi-4-mini-reasoning` | Mathematics, proofs, logic, step-by-step reasoning |
| Programming | `qwen2.5-coder-3b-instruct` | Code generation, debugging, refactoring, SQL |
| Function Calling | `functiongemma-270m-it` | Approved safe local tool calls |
| Semantic Memory (Primary) | `text-embedding-embeddinggemma-300m` | Dense vector embeddings |
| Semantic Memory (Alt) | `text-embedding-nomic-embed-text-v1.5` | Lightweight alternative embeddings |

## Native Reasoning Controls

ASTER AI reads each model's `capabilities.reasoning.allowed_options` and `default` from LM Studio's `GET /api/v1/models` response. Use the single **Reasoning** selector beside the chat input for Text interactions. Set independent per-model Voice preferences under **Settings → Voice & Safety**. **Auto** omits a reasoning parameter and keeps that model's LM Studio default. Only options advertised for the selected model are selectable; models without reasoning metadata disable the controls. Voice interactions default to **Off** when that model advertises `off`.

The chat client streams through `POST /v1/chat/completions`, so explicit settings are sent with `reasoning_effort` (`off` maps to `none` on this OpenAI-compatible endpoint). LM Studio 0.4.8 added support for this parameter and reasoning capability metadata. For a model that rejects an explicit option, ASTER reports the API error and does not retry with Auto or claim that reasoning was disabled. Reasoning appears in a separate collapsible panel, is persisted separately from the assistant answer, and is excluded from stored assistant content, model context, conversation summaries, semantic memory indexing, and SAPI playback.

## Context, Summaries, and Memory

Conversation summaries are stored separately from original message history, updated incrementally, and marked as untrusted context. Context construction prioritizes recent messages and bounds oversized context payloads. Manual summarization is serialized against text and voice inference. Sensitive-marker or tombstoned messages are excluded from summary input. Summary generation remains model-dependent, and cooperative cancellation waits for an active native stream call to return.

## Resource Management and Performance

### Resource Management Modes

Native delegates allocation to LM Studio, Adaptive (default) treats configured RAM headroom as a soft target and allows LM Studio to attempt allocation when estimates are uncertain, and Strict applies the conservative pre-load estimate gate. Critical-memory protection and genuine LM Studio allocation error handling remain active. CPU RAM and VRAM are managed as separate pools.

Admission estimates CPU weights, GPU weights, KV cache, and runtime overhead separately. It credits only measured dedicated free VRAM after a safety reserve; CPU and GPU memory are never added together. LM Studio's pre-load offload choice is not always exposed, so the GPU split is an uncertain estimate and warnings say so. Context can be reduced in Settings when KV cache is the limiting estimate. Model loading checks measured OS available RAM against a conservative model-size estimate and the configured headroom; if necessary it unloads inactive LM Studio instances (including embedding/function models), rechecks available RAM, and gives an actionable failure when admission remains insufficient. Model file size is only an estimate of runtime memory; GPU offload and shared-memory behavior can differ.

Settings → Routing provides Eco, Balanced, and Performance profiles. They apply conservative context caps (2K, 4K, and 6K respectively), enable automatic memory indexing only in Balanced/Performance, and define animation/retention policy values. The configured context remains an upper bound, and discovered model context metadata further clamps requests. Profile budgets are policy choices, not measured performance claims. Token counts remain approximate because ASTER does not have each model's tokenizer locally. Conversation history remains complete in SQLite; only request context is trimmed.

### Telemetry and Diagnostics

The hardware monitor reports live CPU/RAM and Windows GPU counters when available. GPU temperature is not currently exposed by the app; no thermal value should be inferred from utilization or VRAM. Unavailable counters honestly display `N/A`. Performance and model loading latency should be read from actual local diagnostics when available rather than estimated from the profile name.

The Performance Diagnostics tab shows measured timings when available and labels missing measurements explicitly. Temperature values appear only if Windows exposes sensors through psutil; a configurable threshold suppresses optional automatic memory indexing under measured thermal pressure. It also reports measured Qt paint-event frequency, average/p95 frame intervals, average/p95 paint duration, missed frame deadlines, and application CPU/RAM usage. Paint-event frequency is explicitly labeled as paint events, not displayed/compositor FPS.

Settings → Performance Diagnostics includes a user-started cold/warm benchmark. It unloads the selected model for each profile, then measures load and cold inference followed by warm inference; the profile comparison option runs Eco, Balanced, and Performance sequentially. Cancel requests stop between native operations and are honored by streaming. RAM statistics are process snapshots; generated token rate remains estimated without a model tokenizer. Animation runs at the profile cadence and drops to 5 Hz under measured low-memory or thermal pressure, recovering after five clear one-second samples.

## Interface and Voice Features

- **Futuristic desktop interface (PySide6):** Custom `QPainter` animated central AI core reacting to assistant state (`STANDBY`, `LOADING MODEL`, `REASONING`, `TRANSMITTING`, `LISTENING`, `VOCALIZING`, `ALERT`), live circular waveform halo, and streaming markdown/code chat bubbles.
- **Interface modes:** Standard keeps the desktop layout; Compact narrows the history sidebar and hides secondary telemetry; Immersive centers the animated core and keeps activity, active model, latest input/response, and the existing input, microphone, speaker, reasoning, and stop controls available. The same core, dock, and telemetry widgets are reparented between layouts. F11 toggles fullscreen; Escape leaves fullscreen first, then returns from Immersive to the prior mode.
- **Themes:** Switch between **ASTER** (violet/blue), **JARVIS** (cyan/ice blue), **ULTRON** (crimson/graphite), and **MATRIX** (emerald/black), with customizable accent, glow intensity, and corner radius.
- **Persistent conversation history:** Searchable SQLite sessions with per-message model attribution, routing labels, latency stats, and separately persisted collapsed reasoning panels. Conversation switching and actions remain safe during background generation.
- **Hardware telemetry:** Live CPU, RAM, GPU, and VRAM monitoring via `psutil` and Windows Performance Counters. Unavailable counters honestly display `N/A`.
- **Offline voice controls:**
  - **TTS (Spoken Replies):** Built-in **Windows SAPI** works fully offline with no extra download.
  - **STT (Microphone Input):** Optional offline `sounddevice` + `faster-whisper` (CPU `int8` so VRAM stays free for LLMs). If not installed, the UI clearly reports its status rather than simulating transcription.
- **Optional microphone reactivity:** During recording, measured amplitude drives modest dot brightness, ripple intensity, and matrix expansion; silence decays smoothly and missing/disabled devices clear the level.

## Dependencies

### Prerequisites

- **Windows 10/11** (tested on AMD Ryzen 5 5600H + RX 6500M + 8 GB RAM)
- **Python 3.10+** (Python 3.12 recommended)
- **LM Studio** running its local server at `http://localhost:1235/v1` with your preferred local models downloaded

### Core Python Packages (`requirements.txt`)

- `PySide6 >= 6.7.0, < 7.0.0` — Desktop UI framework and custom `QPainter` rendering
- `httpx >= 0.27.0, < 1.0.0` — Localhost HTTP client and SSE streaming
- `psutil >= 6.0.0, < 8.0.0` — CPU and RAM telemetry
- `numpy >= 1.26.0, < 3.0.0` — Local float32 cosine similarity vector search
- `pytest >= 8.0.0, < 9.0.0` — Unit test suite

### Optional Offline Voice Packages

- `sounddevice >= 0.4.6` — Live microphone audio capture and core waveform reactivity
- `faster-whisper >= 1.0.3` — Fully offline speech-to-text (CPU `int8`)
- `pyttsx3 >= 2.90` — Optional cross-platform offline TTS alternative

## Project Structure

```text
Aster Ai/
├── aster_ai/
│   ├── __init__.py         # Package name and version metadata
│   ├── config.py           # Hardware-tuned defaults, role patterns, safe paths
│   ├── llm_client.py       # LM Studio API client, single-LLM enforcement, streaming
│   ├── router.py           # Automatic intent router and manual override logic
│   ├── storage.py          # SQLite persistence, reasoning history, token-budgeted context
│   ├── monitor.py          # Real CPU, RAM, GPU, VRAM telemetry
│   ├── memory.py           # SQLite + NumPy semantic vector memory
│   ├── tools.py            # Sandboxed allowlist tools and AST math evaluator
│   ├── voice.py            # Offline Windows SAPI TTS + optional faster-whisper STT
│   ├── performance.py      # Performance profiles and diagnostics
│   └── ui/
│       ├── theme.py        # ASTER, JARVIS, ULTRON, MATRIX palettes and styling
│       ├── core_widget.py  # Animated central AI core
│       ├── telemetry_widget.py
│       ├── chat_widget.py  # Streaming markdown/code bubbles and reasoning panels
│       ├── dialogs.py      # Settings, Memory Vault, Permission Approval dialogs
│       └── main_window.py  # Command-center layout and background workers
├── tests/
│   ├── test_core.py
│   ├── test_integration.py
│   ├── test_interface_modes.py
│   ├── test_performance.py
│   ├── test_reasoning_controls.py
│   ├── test_settings_ui.py
│   ├── test_voice_stability.py
│   └── test_live_lmstudio.py   # Live end-to-end LM Studio verification
├── data/                   # Runtime SQLite DB and logs (gitignored, created automatically)
├── workspace_notes/        # Default sandboxed notes directory (contents gitignored)
├── run.py
├── requirements.txt
├── requirements-voice.txt
├── install.bat
├── install_voice.bat
└── launch.bat
```

## Installation and Launch

1. **Start LM Studio's local server** on port **1235** (`http://localhost:1235/v1`).
2. **Install dependencies** (one-time, requires internet):
   - Double-click `install.bat` (creates `.venv` and installs all core packages from `requirements.txt`).
   - Or manually:
     ```powershell
     python -m venv .venv
     .venv\Scripts\python.exe -m pip install -r requirements.txt
     ```
3. **Launch ASTER AI** (100% offline from here on):
   - Double-click `launch.bat`
   - Or manually:
     ```powershell
     .venv\Scripts\python.exe run.py
     ```

### Enabling Optional Offline Microphone Input (STT)

```powershell
install_voice.bat
```

The optional packages are listed in `requirements-voice.txt` and install into the existing `.venv`. Restart ASTER AI, then open **Settings → Voice & Safety** to choose a microphone, run a microphone/SAPI diagnostic, and choose Whisper Tiny or Base. Tiny is the default for lower RAM use. Inference uses CPU INT8 and does not use GPU VRAM.

Whisper model files are never fetched automatically. In Settings, click **Download Whisper Model** while online, then **Check Model Cache** to verify the local snapshot. Downloads report file progress, retry transient failures, and show the Hugging Face exception category and cause. The LM Studio loopback restriction applies only to LM Studio requests; Whisper downloads use Hugging Face Hub's normal TLS-verified connection and system proxy settings. You can also click **Import Local Model Folder** for a manually downloaded Faster Whisper folder containing `model.bin`, `config.json`, and a tokenizer/vocabulary file. Once cached/imported, microphone transcription uses the local model offline.

## Running Verification Tests

Offline unit and integration tests (no LM Studio needed):

```powershell
.venv\Scripts\python.exe -m pytest -q
```

The offline suite uses `QT_QPA_PLATFORM=offscreen` for UI tests and mocks/fakes LM Studio, hardware, monitor, and audio APIs. It covers reasoning capability discovery, per-model Text/Voice preference persistence and switching, request parameters, separated streamed reasoning, reasoning history persistence, session switching and background generation lifecycle, cancellation and deletion, interface modes, themes, performance profiles and diagnostics, monitoring, voice stability, and core regressions. Full suite at V2.0.8: **127 passed**.

For local reasoning verification, start the LM Studio server and refresh models in ASTER. Use the single chat selector for Text, and **Settings → Voice & Safety** for the independent Voice preference by model. Confirm a model without reasoning metadata disables the relevant selector, Auto follows the model default, and rejected explicit settings appear as errors rather than being silently ignored. The speaker icon toggles SAPI replies; the microphone starts, stops, or cancels STT independently. LM Studio 0.4.8 or newer is required for the documented `reasoning_effort` and capability metadata support. Automated UI tests use mocked devices and do not verify live microphone/SAPI, live LM Studio inference, target-display visuals, or packaged Windows restart/shutdown behavior.

Live end-to-end verification against a running LM Studio server:

```powershell
.venv\Scripts\python.exe tests\test_live_lmstudio.py
```

## Security Policy

- **Localhost Only:** `LMStudioClient` refuses non-loopback URLs (`localhost`, `127.0.0.1`, `::1`).
- **No Arbitrary Shell:** No `shell=True`, no raw terminal tool, no dynamic `eval()`/`exec()`.
- **Path Sandboxing:** `resolve_safe_project_path()` blocks directory traversal (`..`) and absolute paths outside the ASTER AI project folder.
- **Explicit Approval Gate:** All write/launch/memory-persist actions pause the worker thread and wait for explicit user approval in `PermissionDialog`.
- **No Personal Data in Git:** Virtual environments, model weights, API keys, credentials, local SQLite databases, logs, and conversation histories are excluded via `.gitignore`.
