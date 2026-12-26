# ASTER AI Source Audit

**Audit date:** 2026-12-26
**Scope:** repository source, tests, dependency and launch files, and README claims. Application functionality was not changed.
**Evidence labels:** **Verified** means directly established from source or command output. **Assumption / unverified** marks behavior that needs a live Windows/LM Studio/device check.

## Executive summary

ASTER AI is a compact Python desktop application. PySide6 provides the UI, worker threads perform model discovery and inference, LM Studio is accessed through a localhost HTTP client, SQLite stores conversations/settings/memories, and NumPy ranks stored embeddings. The main source areas are separated by responsibility, but `ui/main_window.py` is a large coordinator and important state is shared across threads.

The core paths are implemented rather than placeholders: model discovery, chat streaming, embedding requests, cosine search, optional Whisper transcription, Windows SAPI speech, model routing, tool approvals, and persistence all have concrete implementations. Several README claims are stronger than the guarantees in code. In particular, widget callbacks from voice threads are not marshalled to the Qt UI thread; an approval wait has no cancellation/timeout; reindexing runs synchronously in the UI and submits all memories in one embedding request; and the single-LLM guard does not budget total system RAM/VRAM or account for all model-size uncertainty.

## Verification performed

- **Verified:** `.\.venv\Scripts\python.exe -m pytest -q` completed with **7 passed**.
- **Verified:** a non-mutating `LMStudioClient.check_connection()` probe returned `LM Studio reachable: False` for the default endpoint.
- **Not run:** `tests/test_live_lmstudio.py` is an integration script that can load/unload models and generate inference. Since LM Studio was unreachable, the live suite could not be run.
- **Not benchmarked:** performance, memory consumption, actual GPU counters, speech devices, model/API compatibility, and Windows UI behavior require the target machine and installed models.
- Local ignored runtime files exist under `data/`; their contents were not part of this source audit.

## Findings

### A1 — High: Voice callbacks update Qt widgets from worker threads

- **Evidence:** `VoiceEngine` invokes `on_level`, `on_result`, and `on_error` from its daemon STT worker (`aster_ai/voice.py:157-219`). The UI passes direct widget-mutating callbacks (`aster_ai/ui/main_window.py:989-1004`). TTS `on_start` and `on_done` callbacks are likewise called from the TTS worker (`aster_ai/voice.py:98-155`) and update the core widget (`aster_ai/ui/main_window.py:942-950`).
- **Impact:** Qt widgets are expected to be accessed on the GUI thread. Cross-thread widget access can cause intermittent rendering faults, hangs, or crashes, especially during live audio updates.
- **Recommended fix:** deliver voice events through Qt signals owned by a GUI-thread `QObject`; keep sounddevice callbacks minimal and queue UI changes. Add a UI-thread dispatch test or focused Windows manual verification.

### A2 — High: Re-indexing can freeze the UI and has an unbounded batch request

- **Evidence:** `MemoryDialog._reindex()` directly calls `SemanticMemory.reindex_all()` in the dialog/UI thread (`aster_ai/ui/dialogs.py:444-455`). `reindex_all()` loads all memory rows, builds a full text list, calls one `client.embed(model, texts)` request, then clears and recreates the table (`aster_ai/memory.py:160-199`).
- **Impact:** large collections can block the interface and exceed LM Studio/model input limits or available memory. There is no batching or progress/cancellation path. Whether the configured LM Studio backend accepts a given batch size is **unverified**.
- **Recommended fix:** move reindex work to a worker, send bounded batches sized against model/context constraints, show progress and cancellation, and replace old vectors transactionally only after the full reindex succeeds.

### A3 — High: A denied or closed approval flow can leave inference waiting indefinitely

- **Evidence:** the inference worker blocks on `_approval_event.wait()` without timeout or stop-event check (`aster_ai/ui/main_window.py:145-153`). Window close sets the generation stop event but does not release the approval event (`aster_ai/ui/main_window.py:1045-1050`).
- **Impact:** a worker may remain blocked after cancellation or during shutdown until the process exits. This can complicate clean shutdown and thread lifecycle.
- **Recommended fix:** use timed waits that check cancellation, and release pending approvals on dialog/window cancellation and close. Make worker shutdown explicit before closing SQLite.

### A4 — High: “Single LLM” is not a total memory budget

- **Evidence:** `ensure_single_llm_loaded()` unloads other loaded models only when their metadata classifies them as large and only when `single_llm_mode` is enabled (`aster_ai/llm_client.py:352-417`). The function-model path explicitly disables this guard (`aster_ai/ui/main_window.py:132-140`); embedding loads also use `single_llm_mode=False` (`aster_ai/memory.py:53-60`). `is_large_llm` depends on reported file size and falls back to treating most unknown-size IDs as large (`aster_ai/llm_client.py:49-70`).
- **Impact:** the option limits some concurrent LLM instances but does not enforce a measured system RAM/VRAM ceiling, unload all smaller models, or account for runtime overhead and GPU offload. Model metadata size is not a reliable measurement of runtime memory. Real behavior for the RX 6500M/driver/LM Studio backend is **unverified**.
- **Recommended fix:** describe the feature as an unload policy, inspect live load state after every transition, account for embedding/function model residency, and add configurable safety headroom based on observed telemetry. Test representative quantizations and context sizes on target hardware.

### A5 — High: Default automatic memory indexing adds an embedding pass to normal turns

- **Evidence:** `memory_auto_index=True` by default (`aster_ai/config.py:89`), is enabled in settings (`aster_ai/ui/dialogs.py:184-189`), and after each successful response `_InferenceWorker` embeds a concatenated user/assistant excerpt and stores it (`aster_ai/ui/main_window.py:253-268`). Retrieval also embeds the prompt when memories exist (`main_window.py:174-186`).
- **Impact:** once memory is populated, a normal turn can require both a retrieval embedding and an indexing embedding, model switching/loading, extra local memory, and extra latency. The actual cost is **hardware/model dependent and unbenchmarked**. Stored memories grow without a retention limit.
- **Recommended fix:** make the latency/storage tradeoff clear in UI, consider indexing opt-in or scheduled/batched, avoid redundant embedding model transitions, and add retention/deduplication controls and collection-size visibility.

### A6 — Medium: Context window enforcement is approximate and can exceed its own budget

- **Evidence:** token count uses a fixed character heuristic (`aster_ai/config.py:126-131`). `build_shared_context()` estimates costs and stops once selected history would exceed budget, but always accepts the first newest message even when that message alone is over budget (`aster_ai/storage.py:354-403`). Model `max_context_length` is discovered but not used to cap the configured context (`llm_client.py:29-46`, `dialogs.py:146-150`).
- **Impact:** the assembled context can exceed the requested limit, and the estimator can miscount code/non-English/tokenizer-heavy content. A configured context larger than a model's supported limit can also fail at load or inference. Exact outcomes vary by model/API and are **unverified**.
- **Recommended fix:** use actual model tokenization where available or clearly label the estimator; truncate/reject a single oversize message; clamp context to discovered model limits and reserve room for response/system overhead.

### A7 — Medium: UI rendering work grows with every streamed token and transcript item

- **Evidence:** `MessageBubble.append_text()` appends to the full accumulated string and re-renders the entire markdown/HTML label each time (`aster_ai/ui/chat_widget.py:163-177`); each chunk also schedules a delayed scroll (`chat_widget.py:278-282`). The scroll view retains all bubbles (`chat_widget.py:203-277`). The core repaints at 33 ms intervals (`aster_ai/ui/core_widget.py:51-53`, `75-109`, `118+`).
- **Impact:** long answers and long conversations can cause repeated parsing/layout and queued scroll work, while the animated core continually repaints. The 30 FPS target is code-confirmed; actual CPU/UI impact on the target laptop is **unbenchmarked**.
- **Recommended fix:** batch UI token updates on a short timer, render only changed suffixes or use a document widget, coalesce scroll events, and virtualize or cap old transcript widgets. Pause/reduce animation when idle or minimized if measurements show a cost.

### A8 — Medium: Embedding search is linear and materializes all matching vectors

- **Evidence:** `SemanticMemory.search()` fetches every vector for the selected embedding model and loops over each row in Python (`aster_ai/memory.py:100-143`); `Storage.fetch_memories()` returns all matching blobs (`aster_ai/storage.py:497-518`). There is no cap, pruning, cache, or benchmark.
- **Impact:** work and temporary memory use grow linearly with the number of memories. README's “sub-millisecond search across thousands” is **not established by tests or benchmark**.
- **Recommended fix:** benchmark realistic data sizes; cache a compact matrix if appropriate, add pagination/retention, and consider an indexed vector backend only if measurements justify the dependency and RAM cost.

### A9 — Medium: Settings are persisted but some controls have no effect or no UI

- **Evidence:** `allow_external_paths_with_approval` is defined as `True` (`aster_ai/config.py:94`) but has no runtime read; path resolution rejects every path outside the project (`aster_ai/tools.py:233-250`). `load_timeout_seconds`, `request_timeout_seconds`, and `stt_model_size` are in config but have no corresponding settings controls (`aster_ai/ui/dialogs.py:39-287`). `memory_auto_index` does have a control and is active.
- **Impact:** users may assume a setting changes behavior when it does not, and some persisted settings are only editable by manually changing the database/config.
- **Recommended fix:** remove dead settings or implement their documented behavior; expose timeout/STT model options only with suitable validation and platform-specific explanation.

### A10 — Medium: Speech recognition installation is optional and can download model data at first use

- **Evidence:** `sounddevice` and `faster-whisper` are not installed by `requirements.txt` and are documented as manual optional dependencies (`requirements.txt`, `README.md`). `WhisperModel(model_size, device="cpu", compute_type="int8")` is initialized on first transcription (`aster_ai/voice.py:204-209`).
- **Impact:** microphone input is unavailable in a core install. If the requested Whisper model is not cached, faster-whisper may need to obtain model files; first-use behavior is therefore not guaranteed offline. CPU `int8` protects VRAM by configuration, but model RAM/latency on an 8 GB machine is **unbenchmarked**.
- **Recommended fix:** add an explicit model download/preflight flow with cache status and offline error messaging, and validate supported model sizes against available RAM. Keep the current optional dependency choice if small core installs are intentional.

### A11 — Medium: Local-only and approval controls have limits that the README does not spell out

- **Evidence:** the client accepts only localhost/loopback hostnames (`aster_ai/llm_client.py:79-88`) and disables environment proxy use (`llm_client.py:138-140`). Tools are allowlisted and write/launch/memory-persist calls require approval (`aster_ai/tools.py:165-210`, `392-439`). However, read-only project file access is unapproved and can read any file under the project root, including locally present configuration/credential files; conversations and tool results are stored in plain SQLite (`storage.py:75-137`, `269-352`).
- **Impact:** content is local by design but not encrypted or isolated from other local users/processes. The project-folder boundary is not a sensitive-file allowlist. This is a design tradeoff; no external data transfer was observed in source beyond localhost LM Studio and optional model acquisition by Whisper.
- **Recommended fix:** document the local data boundary, optionally exclude sensitive filenames from file-read tools, and consider OS-level file permissions or encryption only if the threat model requires it. Add tests for URL parsing edge cases and path symlinks.

### A12 — Medium: Tool math evaluator has no input-size or operation-count limit

- **Evidence:** `safe_eval_math()` parses arbitrary-length expression strings and recursively evaluates allowed arithmetic operators (`aster_ai/tools.py:213-231`). Exponent magnitude is bounded, but expression length/depth and numeric magnitude are not.
- **Impact:** a pathological deeply nested or very large expression can consume CPU/stack or raise arithmetic exceptions. The tool catches exceptions at dispatch, but no resource limit exists. Exploitability in the intended local assistant use is **not established**.
- **Recommended fix:** cap input length and AST node/depth count, reject non-finite results, and add boundary tests.

### A13 — Low: Tests cover a narrow offline core and leave high-risk integration paths untested

- **Evidence:** `tests/test_core.py` has seven tests for routing, basic storage/context, path/math guards, tool denial, and cosine search. There are no automated tests for Qt behavior, worker lifecycle, actual HTTP response formats/errors, model load/unload failure paths, settings validation, TTS/STT callbacks, or memory reindexing. `test_live_lmstudio.py` is an executable integration script rather than a pytest test case.
- **Impact:** the passing suite confirms a useful subset but not the application's main live workflows. No UI or hardware confidence should be inferred from the seven passing tests.
- **Recommended fix:** add mocked HTTP tests, worker/approval lifecycle tests, memory batch/transaction tests, and a Qt signal/thread-affinity test. Keep live model tests opt-in and clearly report prerequisites.

### A14 — Low: Dependency and architecture costs are modest but not measured

- **Evidence:** the core requirements are PySide6, httpx, psutil, NumPy, and pytest (`requirements.txt`). `pytest` is a development/test dependency included in the production installer. Optional `pyttsx3` is documented but Windows defaults to PowerShell SAPI. Most coordination/state flow is concentrated in `aster_ai/ui/main_window.py` (about 1,050 lines); the project has no packaging metadata, type/lint configuration, or platform service abstraction.
- **Impact:** no obvious heavyweight unused core runtime package was found. Shipping pytest increases installed footprint; `faster-whisper`/`ctranslate2` can add substantial disk/RAM cost when installed. Monolithic coordination makes lifecycle and UI-thread behavior harder to test.
- **Recommended fix:** split runtime and development requirements if packaging matters; add a small static-check configuration and gradually extract worker/service orchestration from the main window. Confirm actual dependency sizes before prioritizing removal.

## Feature status

| Area | Source evidence | Audit assessment |
| --- | --- | --- |
| LM Studio | `llm_client.py` discovery fallbacks, load/unload, streaming, chat, embedding endpoints | Implemented; live compatibility and version-specific response shapes unverified. |
| Routing | `router.py` regex intent classification, role matching, manual selection | Implemented; heuristic and role availability can misroute/fallback. No confidence scoring. |
| Semantic memory | SQLite BLOB vectors, LM Studio embeddings, cosine score, manual add/delete/reindex, optional Q&A indexing | Implemented; no retention cap, batch reindex, or migration/indexing strategy. |
| Voice | Optional sounddevice + faster-whisper CPU int8; Windows PowerShell SAPI TTS | Implemented behind optional STT packages; UI callback thread issue and offline first-use caveat. |
| Animation/UI | Custom QPainter animation, theme palettes, telemetry, chat bubbles | Implemented; repeated rich-text rerender and cross-thread voice updates risk responsiveness/stability. |
| Persistence | SQLite WAL, settings, sessions, messages, vectors, tool audit | Implemented; plain local storage, no schema migration framework or retention policy. |
| Permissions | Tool allowlist, AST math, project path resolution, confirmation dialog | Meaningful safeguards exist; no shell tool. Read access is broad within project root; approval wait lifecycle needs hardening. |
| Hardware optimization | 4096 context default, CPU int8 STT, optional single-LLM unload policy, telemetry | Intent is visible in code; no actual RAM/VRAM admission control or performance benchmark. |

## Prioritized development roadmap

1. **P0 — Correctness and shutdown:** marshal all voice/TTS callbacks to the GUI thread; make approval waits cancellable and ensure workers finish before storage closes. Add focused regression tests.
2. **P1 — Memory safety and responsiveness:** move reindexing off the UI thread, use bounded batches and transactional replacement, add progress/cancel handling, and bound expression input size.
3. **P1 — Hardware behavior:** define the real single-model policy including embedding/function models; respect model context metadata; measure RAM/VRAM and load latency with representative models on the target laptop.
4. **P2 — Memory and transcript scale:** benchmark vector search and long transcripts; add retention/deduplication and UI update batching where benchmarks show need.
5. **P2 — Settings and privacy clarity:** remove or implement unused settings; document plain local storage and project read scope; add sensitive-file exclusions if desired.
6. **P3 — Test and packaging quality:** cover mocked LM Studio API flows and worker/UI lifecycle; keep live tests opt-in; separate test dependencies from end-user runtime dependencies if install size warrants it.

## Overall risk

The codebase has a coherent offline-first structure and working offline unit tests, with no shell execution path found. The highest practical risks are Qt thread-affinity violations in voice callbacks, blocking/non-cancellable worker paths, and unbounded reindex/automatic memory costs on 8 GB RAM. LM Studio API compatibility, target-device GPU telemetry, and real model memory behavior remain unverified because the local server was unavailable during this audit.
