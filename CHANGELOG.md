# Changelog

## V1.3.4 — Integration and Verification

- Fixed context assembly so oversized system/summary content and an oversized newest message are bounded to the available context budget. Recent messages remain prioritized; the complete source messages remain in SQLite.
- Manual summarization now refuses to overlap text/voice inference, and inference refuses to start while a summary job is active. Summary inputs that match sensitive-memory markers or rejection tombstones are excluded, preventing summaries from bypassing memory privacy controls.
- Verification: **70 passed**. Added context-budget regression coverage. Database schema remains additive; no existing rows are rewritten by migration.
- Live LM Studio and physical GUI/audio checks were unavailable in this verification environment. Cancellation during an active native model call remains cooperative and completes when that call returns. Keyword-based sensitive detection can miss unmarked sensitive content.

## V1.3.3 — Conversation Summarization

- Added the **Summarize Conversation** action on Ctrl+Shift+S. It runs in a Qt worker, reuses the currently selected model without loading another model, and a second invocation requests cancellation. Overlapping jobs are prevented.
- Automatic summarization remains configurable and incremental. Both paths preserve recent messages, keep original SQLite messages unchanged, defer under RAM/thermal pressure, and commit only successful non-cancelled results. Summaries are stored separately and injected with an untrusted-data label.
- Regression suite: **69 passed**. Added summary preservation coverage for cancellation/failure and original-history preservation.
- Remaining limitation: summarization content quality and resource usage depend on the active model; manual operation requires an already selected/available chat model. Cancellation waits for the current native streaming call to return.

## V1.3.2 — Memory Vault and Privacy

- Added a thread-safe sensitive-memory approval signal from the inference worker to a GUI confirmation dialog. The proposed content and category are shown; the default button is Reject. Timeout, cancellation, window closure, and dismissal resolve to rejection. Rejection is caught as an optional indexing outcome and does not fail the conversation.
- Rejected proposal content is stored only as a normalized SHA-256 tombstone, without retaining plaintext. Duplicate proposals are skipped before embedding/persistence. Manual Memory Vault additions retain their explicit confirmation path.
- Memory Vault displays category, source, timestamp and relevance score, supports search and inspect/edit, and recomputes embeddings after edits. Existing deletion tombstones are preserved.
- Verification: **67 passed**. Added approval/rejection and duplicate-tombstone regressions. No database contents were reset.
- Limitation: sensitivity detection uses local keyword patterns and can miss sensitive data without known markers; it does not claim comprehensive classification.

## V1.3.1 — Memory Processing

- First ran the full suite against the latest Memory Vault changes: **62 passed**.
- Re-indexing now uses bounded embedding batches (default 8, capped at 32), Qt signal progress, and cancellation between native batches. Replacement vectors are staged and committed transactionally; cancellation or batch failure preserves existing rows. Invalid vector dimensions are rejected.
- Added a bounded 128-entry embedding cache. Automatic indexing can be disabled or limited to explicit remember/preference/project requests, and optional indexing is deferred under measured RAM headroom or thermal pressure.
- Final regression suite: **64 passed**, including selective-indexing and transactional rollback coverage. Adaptive resource management remains unchanged.
- Conversation summarization and broader V1.3 retrieval/category work remain out of scope for this release.

## V1.2.6 — Resource Management Regression Repair

- Added Native, Adaptive (default), and Strict resource modes. Adaptive treats configured RAM headroom as soft and allows LM Studio to attempt allocation when estimates are uncertain; Native delegates to LM Studio; Strict retains conservative pre-load checks.
- All modes retain critical-memory protection and surface genuine LM Studio load failures. Normal and voice inference use the configured mode; benchmarks use the same client admission path.
- Live user testing confirms model inference and benchmarks work. Automated test suite: **61 passed**, including dedicated mode and critical-memory regression cases.
- Benchmark limitations: generation speed is estimated without a model tokenizer; RAM peak is not high-frequency verified; VRAM and temperature readings may be unavailable; first-token timing varies by stream/server event timing and is inconsistent for strict comparisons.

## V1.2.4 — GPU-Aware Resource Admission

- Replaced the single `model file size × 1.5` RAM check with separate CPU weight, GPU weight, KV cache, and runtime overhead estimates. Dedicated VRAM is credited only from measured Windows counters after a 512 MiB reserve; CPU RAM and VRAM are never summed into one pool.
- Admission reuses already loaded target instances without charging their weights again, unloads inactive instances under pressure, then rereads available RAM before deciding. Both normal inference and benchmark use `ensure_single_llm_loaded`, so they share this policy. Context reduction lowers the estimated KV cache.
- Warnings distinguish measured available RAM/VRAM from estimates and state that pre-load LM Studio offload settings may differ. No driver or hardware setting is changed.
- Verification: **56 passed**, preserving 54 tests and adding GPU partition and low-memory regression tests. Live RX 6500M counters and Gemma loading were not available for verification; admission remains conservative where offload metadata is absent.

## V1.2.3 — Performance Finalization

- Connected measured Whisper model initialization and transcription durations to Performance Diagnostics as separate metrics.
- Added a user-started cold/warm benchmark in Settings. It uses LM Studio admission control, unloads the selected model for cold starts, measures cold then warm inference, captures first-token/total latency and RAM snapshots, and labels generation rate as estimated. Users can run the current profile or compare Eco, Balanced, and Performance. Cancellation is checked between loads and through the stream stop event; an in-progress model load is not forcibly interrupted.
- Connected animation cadence to profile refresh rates. Measured RAM below configured headroom or a measured sensor above the thermal warning threshold engages 5 Hz throttling. Five consecutive clear telemetry samples restore the profile rate (hysteresis). Unavailable thermal sensors do not trigger throttling.
- Tests: **54 passed** (52 existing plus two regressions for hysteresis and benchmark worker/profile wiring). Live LM Studio benchmark and temperature sensor behavior were not run in this environment.
- Remaining limitation: RAM peak is a process snapshot at benchmark sample boundaries, not a high-frequency peak; token/s uses the documented character-based estimate. Cold/warm benchmarking requires a reachable LM Studio model.

## V1.2.2 — Diagnostics and Thermal Awareness

### Implemented

- Added a Performance Diagnostics tab showing measured model load, first-token, generation, total-response, and memory retrieval timings, plus profile, RAM/VRAM availability, and explicit unavailable labels. Prompt processing speed is unavailable because LM Studio does not expose a reliable phase timing on the current stream path.
- Added psutil CPU/GPU temperature discovery where the OS exposes sensors, a configurable warning threshold, and a measured-only thermal pressure predicate. Automatic memory indexing is skipped while a measured sensor is at/above the warning threshold. No hardware controls are changed.
- Added a cancellable benchmark measurement helper that collects response latency, estimated generation rate, RAM before/after/peak snapshot and optional first-token timing. Generation tokens/sec are explicitly marked as estimates because no model tokenizer is available.
- Added regression tests for unavailable diagnostics and thermal-pressure decisions.

### Remaining limitations and verification

- Benchmark execution is not yet exposed as a Settings button or profile comparison workflow; cold-start and warm-model repeat orchestration remains unfinished. The helper performs one caller-initiated sample only.
- Temperature sensor coverage depends on psutil/OS exposure. GPU temperature is commonly unavailable on this Windows/Radeon setup; no live sensor was verified here. Animation throttling is not connected to thermal pressure yet; only optional auto-indexing is reduced.
- Whisper latency is not yet wired from the voice worker into the unified diagnostics snapshot; it displays unavailable until a reliable callback is connected.
- Ran `& '.\.venv\Scripts\python.exe' -m pytest -q`: **52 passed**, preserving all 50 prior tests and adding two diagnostics/thermal regressions. `git diff --check` reported no whitespace errors.
- No live model, microphone, benchmark, or thermal sensor checks were performed.

## V1.2.1 — Adaptive Resource Admission

### Implemented

- LM Studio model discovery remains the source of live loaded-instance state. Model admission now checks measured OS available RAM with `psutil` against a conservative estimated requirement (model file size × 1.5, or 2 GB when absent) plus configurable RAM headroom. The UI reports measured available RAM separately from the estimate.
- Under insufficient headroom, the loader attempts to unload inactive loaded model instances, including embedding/function models, then rechecks measured available RAM. It fails with an actionable error if admission still fails. Already loaded targets at a sufficient context are reused without a reload.
- Added regression coverage for admission boundaries. Whisper remains CPU INT8 and is represented by the configured headroom rather than falsely counted as an OS-measured allocation.

### Remaining limitations and verification

- Full unified latency diagnostics and repeatable cold/warm benchmark UI are not included in this incremental change; per-stage inference metrics need explicit stream instrumentation. No latency or tokens/sec values are fabricated.
- Temperature sensor enumeration is not implemented. Windows sensor availability varies by device/driver; the app reports thermal data unavailable rather than inferring it. Temperature warning thresholds and thermal-triggered throttling remain pending.
- RAM requirement is an estimate and does not capture GPU offload, shared memory, allocator fragmentation, or other process-specific usage. OS available memory is measured. Admission can conservatively reject a model that LM Studio might load.
- Ran `& '.\.venv\Scripts\python.exe' -m pytest -q`: **50 passed** (49 prior tests preserved, one admission regression added). No live LM Studio, microphone, thermal sensor, or benchmark run was performed.
- Settings, microphone, reasoning, and cancellation regressions remain covered by the existing suite; hardware microphone behavior is not asserted by mocked tests.

## V1.2 — Adaptive Performance Engine

### Implemented

- Added configurable Eco, Balanced (default), and Performance policies with bounded context budgets, automatic memory indexing policy, animation rate target, and model retention policy values. Settings exposes profile and RAM headroom target.
- Inference context now respects both the profile/configured cap and the selected model's advertised maximum context. Response reserve is computed within that effective budget; SQLite history remains untouched.
- Hidden/minimized core animation skips state updates/painting work. Existing rendering design is preserved.
- Added profile-budget regression tests. These values are policy limits, not benchmark measurements.

### Remaining limitations and verification

- Intelligent loaded-model retention/admission and measured RAM headroom enforcement require live LM Studio load-state behavior and memory accounting. Existing LM Studio discovery reports actual `loaded_instances`; this release does not yet make automatic multi-model retention decisions from RAM estimates.
- Model loading, first-token, token/sec, response, retrieval, and transcription timings are not yet surfaced together as a diagnostics panel. No performance benchmarks were invented.
- Thermal sensors are unavailable through the current monitor. UI now documents the absence; it does not infer temperature from utilization.
- Token counting remains a conservative character estimate; no model tokenizer is available through the current client. Model context is clamped when advertised, and full SQLite history is preserved.
- Run `& '.\.venv\Scripts\python.exe' -m pytest -q` for local regression verification. Hardware, thermal, and live LM Studio checks require the Windows target machine and are not claimed here.

## V1.1.5 — Reasoning API Compatibility

### Root cause and repair

- Gemma 4 advertised binary reasoning capabilities (`off` and `on`), but ASTER forwarded the UI value `on` unchanged to the OpenAI-compatible `POST /v1/chat/completions` endpoint. That endpoint accepts `reasoning_effort` values such as `none`, `minimal`, `low`, `medium`, `high`, and `xhigh`, so LM Studio rejected `on` with HTTP 400.
- Kept the existing OpenAI-compatible streaming and tool-capable request path. Mapped advertised binary `off` to `reasoning_effort: none` and binary `on` to `reasoning_effort: medium`; multi-level values continue to map to their corresponding API values. Auto continues to omit the parameter entirely. Unsupported explicit values still produce an actionable error rather than silently falling back.
- The binary On mapping is based on LM Studio's API error's accepted-value list and reports from live Gemma 4 testing in the [LM Studio issue tracker](https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/2592); an independent [LM Studio reasoning adapter](https://github.com/NousResearch/hermes-agent/blob/main/agent/lmstudio_reasoning.py) uses the same `off → none`, `on → medium` mapping.

### Verification and remaining limits

- Added regression assertions for binary and multi-level mapping and updated streaming request coverage to assert the exact `reasoning_effort` sent for On and Off.
- Ran `& '.\.venv\Scripts\python.exe' -m pytest -q`: **45 passed**, preserving all 40 tests that passed before V1.1.5 and adding five mapping cases.
- `git diff --check` completed without whitespace errors. Git reported only its standard LF-to-CRLF working-copy notices.
- Live On/Off inference: **not performed**. No LM Studio process was running in the local environment, so a live endpoint request could not be made. The target machine's installed server version remains unverified here.
- Local verification: start LM Studio with a reasoning-capable model, refresh model discovery, set that model to On and Off in turn, and confirm the request completes without HTTP 400. Check Auto separately to confirm it uses the model default by omitting `reasoning_effort`.

## V1.1.4 — Settings Repair and UI Cleanup

### Confirmed root cause and repairs

- Reproduced the Settings failure by constructing the real `SettingsDialog`: it raised `NameError: name 'QTimer' is not defined` at the Voice Diagnostics watchdog initialization. V1.1.3 used `QTimer` without importing it. Added the missing Qt import and added an offscreen Qt regression test that constructs, shows, and closes Settings.
- Added a guarded Settings open path that records the exception type and traceback locations in the local diagnostic log and shows a readable error notification. The app's global unhandled UI exception hook likewise logs the stack without exception text, so private prompt/response content is not written to the log.
- Reduced the chat dock to one Text reasoning selector. Moved independent per-model Voice reasoning preferences to Settings → Voice & Safety. Auto, model-specific support, persistence, and native API request behavior are preserved.
- Replaced the Voice ON/OFF text button with an accessible speaker icon toggle. Microphone, reasoning, and speaker controls have tooltips. Mic capture, Stop/Cancel, and SAPI toggling remain separate controls.

### Verification and remaining limits

- Ran `& '.\.venv\Scripts\python.exe' -m pytest -q`: **40 passed**; all 35 V1.1.3 tests remain passing.
- Added Qt tests for Settings construction/opening, per-model Voice preference changes, the Text selector's supported options and persistence, SQLite configuration persistence across reload, independent mocked microphone/speaker controls, and notification/log privacy on a settings exception.
- Confirmed in this environment: dialog construction/show/close, voice preference UI changes, database round-trip, and mocked input/output control state transitions. The tests use a mock microphone and do not exercise physical audio.
- LM Studio and SAPI live checks were not performed. The installed LM Studio version remains unverified; native reasoning request behavior is covered by mocked API tests.

## V1.1.3 — Adaptive Reasoning Controls

### Implemented

- Read `capabilities.reasoning.allowed_options` and `capabilities.reasoning.default` from `GET /api/v1/models`. Models that omit this metadata are treated as not advertising native controls; `off` is never assumed to be supported.
- Added per-model Text and Voice reasoning selectors beside the chat input. Each selector shows Auto plus only the options advertised for the active/routed model, is disabled when unsupported, and saves its preference in the existing app configuration. Voice defaults to Off only if the model advertises Off. Changing a preference saves configuration and affects the next request without reloading a model.
- Resolve the preference after routing, against the model actually selected for the request. Auto omits a parameter so LM Studio uses its model default. The existing `/v1/chat/completions` stream sends `reasoning_effort`; Off maps to `none` for the OpenAI-compatible API. HTTP 400/422 errors for explicit settings are surfaced with guidance and are never retried as Auto.
- Stream separated `reasoning_content`/`reasoning` deltas into an optional collapsible reasoning panel. Also split inline `<think>...</think>` content across streaming chunk boundaries. Reasoning does not enter the final answer, SQLite assistant message, semantic memory indexing, or SAPI speech. Existing streaming and cancellation paths remain in use.

### API compatibility

- LM Studio's native `POST /api/v1/chat` documents `reasoning` values `off`, `on`, `low`, `medium`, and `high`, and errors when an unsupported setting is used.
- ASTER's existing client uses OpenAI-compatible `POST /v1/chat/completions`, for which this implementation uses `reasoning_effort`. LM Studio 0.4.8 release notes add `reasoning_effort` and `/api/v1/models` reasoning capability metadata. The installed LM Studio version on the target machine was not queried in this environment; older versions or models may reject explicit settings, which ASTER displays as an error without fallback.
- References: [LM Studio chat API](https://lmstudio.ai/docs/developer/rest/chat), [model listing API](https://lmstudio.ai/docs/developer/rest/list), [LM Studio 0.4.8 changelog](https://lmstudio.ai/changelog/lmstudio/lmstudio-v0.4.8).

### Tests and local verification

- Ran `& '.\.venv\Scripts\python.exe' -m pytest -q`: **35 passed** (the 25 existing tests remain passing, plus 10 reasoning regression cases).
- Regression coverage includes capability discovery, unsupported models/options, distinct per-model Text/Voice preferences and model switching, Auto omission, correct request parameter values, separate/inline reasoning stream handling, final-only mocked voice playback, and explicit API errors without fallback.
- Local verification: start LM Studio 0.4.8 or newer on the configured loopback port, refresh model discovery, and use the Text and Voice selectors beside chat input. Check an off-capable model, an on-only model, and a model with no reasoning metadata; confirm model-specific preferences return when switching models. Send a text request and a voice request, inspect the collapsible reasoning section, then verify SAPI reads only the final answer. The live LM Studio version, GPU, and SAPI were not tested here.

## V1.1.2 — Voice Pipeline Diagnostics and Repair

### Diagnosed root causes

- **Verified in source:** pressing Stop set `_stt_stop`, and the worker checked that event before transcription. That return path discarded the samples it had just captured and skipped both result and terminal callbacks. This explains why the UI could show Processing and then return without recognized text.
- **Verified in source:** an empty transcription reached the result callback but the main window ignored the empty string, so no explicit “no speech recognized” state or useful clue was shown.
- **Verified in the Faster Whisper 1.2.1 integration path:** model initialization can fall back to fetching tokenizer assets if they are absent. Previous folder validation did not require the tokenizer, so an imported folder could look usable while local initialization tried hidden network access. The supplied imported model itself was not available for inspection, so its validity is not asserted.
- **Not verified as the cause on the user's machine:** microphone device selection/permissions, the imported folder's exact contents, and CPU inference on that specific model. The diagnostics actions now expose evidence for each stage.

### Implemented

- Split recording Stop from cancellation. Stop now finishes capture and transcribes the captured audio; Cancel marks cancellation and reports completion only after any active native Whisper call returns.
- Added terminal status callbacks for completed, empty, cancelled, and failed operations, including preflight failures such as missing dependencies or an uncached model. Worker exceptions retain their type and full message.
- Added independent diagnostics for device selection and live level, in-memory microphone recording and playback, local CTranslate2 folder validation and CPU INT8 load, WAV transcription, microphone-only transcription, and full voice-to-response flow.
- Require `model.bin`, `config.json`, and `tokenizer.json`; parse the JSON files and initialize Faster Whisper with `local_files_only=True`. This prevents tokenizer fallback downloads during local inference. Transcription consumes the complete segments iterator and reports raw text, timing, sample counts, language, VAD setting, and model path/status.
- Added a temporary VAD disable option and PCM WAV decoding/resampling to mono 16 kHz float audio. Microphone recordings remain in memory and are not written to disk.
- Added a 120-second diagnostic watchdog message. It reports that native loading/inference is still active and that cancellation is pending; it does not claim that a running native call has stopped.
- Throttled diagnostic metric text rendering while preserving the live amplitude meter.

### Tests and verification

- Ran `& '.\.venv\Scripts\python.exe' -m pytest -q`: **25 passed**.
- Added regression coverage for invalid model folders, zero-sample capture, empty transcriptions, worker exceptions and recovery, cancellation arriving during native inference, and existing mocked offline/local model behavior.
- Tests mock microphone, Whisper and network-facing dependencies. No live microphone, imported user model, Hugging Face download, GPU, or LM Studio test was performed. Microphone and imported-model hardware verification remain pending on the target Windows 11 machine.

### Remaining limitation

- Faster Whisper's native CPU inference call cannot be safely terminated from Python while it is executing. A cancellation request takes effect once native inference returns; a stuck native call can therefore keep the diagnostic operation active. The watchdog makes this state visible rather than reporting a false cancellation.

## V1.1 — Stability and Voice Repair

### Implemented

- Routed STT level/result/error and TTS lifecycle/error notifications through Qt signals; UI handlers ignore late events during shutdown.
- Added an orderly close flow that cancels pending approvals and inference, stops voice workers, and closes SQLite after worker completion.
- Added bounded approval waiting: cancellation and the five-minute timeout are treated as denial and do not bypass the existing permission gate.
- Buffered streamed UI updates at 50 ms intervals, coalesced scroll requests, and render the complete final response when generation finishes.
- Added `requirements-voice.txt` and `install_voice.bat` for optional voice packages in the existing virtual environment.
- Added microphone device selection and capture test, voice dependency diagnostics, Windows SAPI test, and explicit Whisper Tiny/Base cache/download controls.
- Defaulted STT to Whisper Tiny and kept CPU INT8 inference. Inference only opens a verified local cache; only the explicit Download button can fetch model files.
- Replaced the generic download failure text with distinct DNS, TLS/SSL, timeout, proxy, Hub/repository, and connection diagnostics that retain the full exception chain. Hub offline/endpoint/proxy/TLS environment settings are visible without printing proxy credentials.
- Added Hugging Face snapshot progress, three resumable attempts, and manual retry from the download button. Added verified registration of a manually downloaded model folder without copying or changing its files.
- Fixed the V1.1 download failure on `pythonw.exe`: its `sys.stderr` is `None`, which made tqdm raise `AttributeError: 'NoneType' object has no attribute 'write'` before a download could proceed. The progress adapter now writes to a quiet in-memory stream and reports progress through the diagnostics panel.
- Added voice device/model settings with defaults that preserve existing databases and model assignments.

### Tests and verification

- Automated tests: from the project root run `& '.\.venv\Scripts\python.exe' -m pytest -q` in PowerShell.
- The suite includes existing core tests plus regression coverage for Qt signal dispatch, missing optional dependencies, approval cancellation/timeout, no implicit model download, voice worker shutdown, download error categories/retry/progress with `sys.stderr=None`, imported-folder validation, and mocked offline use of a local cached path.
- Live microphone, Windows SAPI playback, GPU telemetry, Whisper download, and LM Studio inference require the target Windows machine and were not claimed as passed by this change.

### Local verification

1. From the project folder, run `install.bat` if the core `.venv` does not exist.
2. Run `install_voice.bat` to install optional microphone/Whisper dependencies. This needs internet access for Python packages.
3. Start ASTER AI, open **Settings → Voice & Safety**, select a microphone and model, and run **Test Microphone**, **Voice Diagnostics**, and **Test Windows SAPI**.
4. While online, click **Download Whisper Model** and watch the progress in the diagnostics panel, then click **Check Model Cache**. If you downloaded model files manually, use **Import Local Model Folder** and select the folder containing `model.bin`, `config.json`, and its tokenizer/vocabulary file. Disconnect network and test the microphone button to confirm cached offline transcription.
5. Run `& '.\.venv\Scripts\python.exe' -m pytest -q` from the project folder for automated tests.

### Remaining limitations

- Microphone input requires a working Windows input device and the optional `sounddevice` and `faster-whisper` packages. Windows microphone privacy settings can block capture.
- Whisper model download requires internet and Hugging Face access; model availability/compatibility depends on that service. No model is downloaded during inference.
- This environment did not perform a real Hugging Face model download or run a real Whisper model. The offline path was regression-tested with a mocked backend; target-machine network and model execution still need local verification.
- The SAPI check invokes a short audible test; successful process output cannot guarantee that speakers are unmuted or physically audible.
- Shutdown waits for an in-flight LM Studio request to return or time out. A stalled server can therefore keep the app in its closing state until the configured request timeout.
