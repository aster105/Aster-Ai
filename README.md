# ASTER AI

A fully offline, futuristic desktop AI assistant inspired by **JARVIS** and **Ultron**, engineered specifically for constrained local hardware:

- **CPU:** AMD Ryzen 5 5600H
- **GPU:** AMD Radeon RX 6500M (4 GB VRAM)
- **RAM:** 8 GB

## Architecture

```mermaid
flowchart TD
    UI["PySide6 Desktop UI\n(JARVIS / ULTRON Themes + Animated Core)"]
    MW["Background Workers\n(Discovery / Inference / Telemetry)"]
    ROUTER["Model Router\n(Auto Intent + Manual Override)"]
    LLM["LM Studio Client\n(localhost:1235 only, Single-LLM Slot)"]
    STORE["SQLite Storage\n(Conversations, Settings, Audit Log)"]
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

### Data & Execution Flow
1. **Model Discovery:** On startup, `LMStudioClient` queries `http://localhost:1235/api/v1/models` (with fallbacks to `/api/v0/models` and `/v1/models`) to detect installed LLMs, embedding models, context limits, and live load state.
2. **Routing:** `ModelRouter` classifies each prompt (or respects a manually locked model) and maps it to the appropriate installed specialist model.
3. **Single-LLM Protection:** Before loading a different large language model, any previously loaded large LLM is unloaded so the 4 GB VRAM and 8 GB RAM remain responsive. Models are loaded at **4096 tokens** context length by default.
4. **Shared Context & Semantic Memory:** All models share the same SQLite conversation history (token-budgeted to fit the configured context window) plus relevant semantic memories retrieved via NumPy cosine similarity.
5. **Streaming & Safe Tool Approval:** Responses stream token-by-token into the chat interface while the central AI core reacts (`REASONING` → `TRANSMITTING`). Any state-changing tool call pauses for explicit user approval before executing.

## Model Routing Roles

| Role | Target Model | Responsibility |
| --- | --- | --- |
| Primary Intelligence | `google/gemma-4-e2b` | General chat, planning, fallback |
| Math & Reasoning | `phi-4-mini-reasoning` | Mathematics, proofs, logic, step-by-step reasoning |
| Programming | `qwen2.5-coder-3b-instruct` | Code generation, debugging, refactoring, SQL |
| Function Calling | `functiongemma-270m-it` | Approved safe local tool calls |
| Semantic Memory (Primary) | `text-embedding-embeddinggemma-300m` | Dense vector embeddings |
| Semantic Memory (Alt) | `text-embedding-nomic-embed-text-v1.5` | Lightweight alternative embeddings |

## Key Features

- **Futuristic Desktop Interface (PySide6):** Custom `QPainter` animated central AI core reacting to assistant state (`STANDBY`, `LOADING MODEL`, `REASONING`, `TRANSMITTING`, `LISTENING`, `VOCALIZING`, `ALERT`), live circular waveform halo, and streaming markdown/code chat bubbles.
- **Dual Themes:** Switch instantaneously between **JARVIS (Blue)** and **ULTRON (Red)**.
- **Persistent Conversation History:** Searchable SQLite sessions with per-message model attribution, routing labels, and latency stats.
- **Hardware Telemetry:** Live CPU, RAM, GPU, and VRAM monitoring via `psutil` and Windows Performance Counters. Unavailable counters honestly display `N/A`.
- **Offline Voice Controls:**
  - **TTS (Spoken Replies):** Built-in **Windows SAPI** works 100% offline immediately with no extra download.
  - **STT (Microphone Input):** Optional offline `sounddevice` + `faster-whisper` (CPU `int8` so VRAM stays free for LLMs). If not installed, the UI clearly reports its status rather than simulating transcription.

## Dependencies

### Prerequisites
- **Windows 10/11** (tested on AMD Ryzen 5 5600H + RX 6500M + 8 GB RAM)
- **Python 3.10+** (Python 3.12 recommended)
- **LM Studio** running its local server at `http://localhost:1235/v1` with your preferred local models downloaded

### Core Python Packages (`requirements.txt`)
- `PySide6 >= 6.7.0, < 7.0.0` — Desktop UI framework & custom `QPainter` rendering
- `httpx >= 0.27.0, < 1.0.0` — Localhost HTTP client and SSE streaming
- `psutil >= 6.0.0, < 8.0.0` — CPU & RAM telemetry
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
│   ├── config.py           # Hardware-tuned defaults, role patterns, safe paths
│   ├── llm_client.py       # LM Studio API client, single-LLM enforcement, streaming
│   ├── router.py           # Automatic intent router & manual override logic
│   ├── storage.py          # SQLite persistence & token-budgeted shared context
│   ├── monitor.py          # Real CPU, RAM, GPU, VRAM telemetry
│   ├── memory.py           # SQLite + NumPy semantic vector memory
│   ├── tools.py            # Sandboxed allowlist tools & AST math evaluator
│   ├── voice.py            # Offline Windows SAPI TTS + optional faster-whisper STT
│   └── ui/
│       ├── theme.py        # JARVIS (blue) & ULTRON (red) QSS palettes
│       ├── core_widget.py  # Animated central AI core
│       ├── telemetry_widget.py
│       ├── chat_widget.py  # Streaming markdown/code message bubbles
│       ├── dialogs.py      # Settings, Memory Vault, Permission Approval dialogs
│       └── main_window.py  # Command-center layout & background workers
├── tests/
│   ├── test_core.py            # Unit tests (router, storage, safety, AST math, memory)
│   └── test_live_lmstudio.py   # Live end-to-end LM Studio verification
├── data/                   # Runtime SQLite DB & logs (gitignored, created automatically)
├── workspace_notes/        # Default sandboxed directory for notes (contents gitignored)
├── run.py
├── requirements.txt
├── install.bat
└── launch.bat
```

## Installation & Launch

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
.venv\Scripts\pip.exe install sounddevice faster-whisper
```

On first microphone use, `faster-whisper` downloads its compact local model once (e.g., `base` int8 CPU model), after which transcription runs completely offline without consuming GPU VRAM.

## Running Verification Tests

Unit tests (offline, no LM Studio needed):
```powershell
.venv\Scripts\python.exe -m pytest tests\test_core.py -v
```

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
