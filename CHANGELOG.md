# Changelog

## V2.0.8 — Session Lifecycle Stability (Stable V2.0 Release)

- Prepared V2.0.8 as the stable V2.0 release. Updated `README.md` for the stable release, aligned package version metadata (`aster_ai.__version__`) to `2.0.8`, and verified release exclusions, Git author/tagger identity using the configured GitHub noreply address, and full offline test suite (**127 passed**).
- Fixed BUG-UI-003: switching conversations while ASTER was processing or streaming caused `RuntimeError` (`Internal C++ object (MessageBubble) already deleted`) from `_on_reasoning_chunk` -> `append_reasoning_text` (and previously `_on_completed` -> `set_text`). Root cause: `clear_messages()` scheduled the active `_active_bubble` for deletion when loading another conversation, but the main window still held and updated that global bubble reference during reasoning, streaming and completion; completion also saved under the currently viewed conversation instead of the request's origin.
- Bound each active inference request to its originating conversation ID with separate live response/reasoning buffers. Conversation switches and new sessions detach the local bubble reference and continue background generation in the originating conversation only; returning mid-generation restores the live partial response and reasoning, while completion persists the assistant message and reasoning only to the origin conversation. Overlapping inference requests remain blocked.
- Guarded reasoning, streaming, flush, tool-result, completion and failure handlers so destroyed or non-displayed conversation widgets never receive updates, and background results/errors cannot leak into the currently viewed session. Background cancellation, active-session deletion (cancels and discards the response), deletion of another session, and application shutdown remain safe.
- Added a processing indicator beside the originating session in the history list while generation is active, updated on switches and cleared after completion, failure, cancellation or deletion.
- Preserved V2.0.7 reasoning persistence and collapsible panels, reasoning exclusions from context/summary/memory/TTS, and single-model/single-generation policies.
- Added offscreen regression coverage for switching during reasoning and response streaming, repeated switching, creating a new session during generation, live restoration before and after completion, overlapping-request rejection, background cancellation, active-session deletion, shutdown during background generation, and correct response/reasoning persistence. Full suite: **127 passed**.
- Limitations: verification uses automated offscreen Qt and fake LM Studio, monitor and audio backends; live LM Studio generation, target-display visual review, and packaged Windows restart/shutdown behavior were not exercised.

## V2.0.7 — Reasoning History Persistence

- Fixed BUG-UI-002: model-provided reasoning is now persisted and restored when reopening conversations. Root cause: streaming reasoning was only appended to the active in-memory bubble; completion saved just the visible assistant text, and conversation loading rebuilt bubbles from stored messages without any reasoning payload.
- Added a separate `message_reasoning` SQLite table keyed one-to-one by assistant message id, with legacy database compatibility (`CREATE TABLE IF NOT EXISTS`, no changes to existing message rows), replacement-only upserts to prevent duplicate entries, and explicit cleanup when conversations are deleted. Older conversations load with empty reasoning and never have reasoning fabricated.
- Restored persisted reasoning into the existing collapsible reasoning panel alongside its corresponding assistant message on conversation open/startup restart. The panel remains collapsed by default, survives Standard/Compact/Immersive mode switches, and keeps reasoning separate from streaming response text.
- Reasoning remains excluded from final assistant content, model context, conversation summaries, semantic memory indexing, and TTS playback. Streaming, cancellation and reasoning On/Off behavior are unchanged.
- Added regression coverage for conversation switching, layout-mode preservation, application restart, legacy database migration, duplicate prevention, conversation deletion cleanup, and reasoning exclusion from context/summaries/memory/TTS. Full suite: **123 passed**.
- Limitations: verification uses automated offscreen Qt and fake LM Studio/audio backends; live LM Studio reasoning streams, target-display visual review, and restart behavior on the packaged Windows build were not exercised.

## V2.0.6 — Immersive User Prompt Display Fix

- Fixed BUG-UI-001: submitted user prompts now display immediately in Immersive mode for both typed prompts and voice transcriptions. Root cause: Immersive reused the voice-status `QLabel` for user input, while synchronization only restored the latest stored user message when that label still matched the initial `"Voice transcript: Ready"` text. Voice stage updates could overwrite the prompt, and opening/creating conversations did not refresh the Immersive snapshot.
- Added a shared Immersive prompt/display synchronization path: submitted prompts render immediately as plain text in the existing Immersive label, voice stages stay in the core/activity display instead of replacing the prompt, and mode/conversation changes read the existing conversation history without appending duplicate messages or widgets. Streaming responses are preserved when switching layouts mid-generation, reasoning stays in the existing separate reasoning panel, and the centered animated core/layout structure is unchanged.
- Added offscreen integration regressions for immediate typed and voice prompt display, duplicate prevention, conversation switching, streaming/reasoning preservation across layout switches, and existing history restoration. Full suite: **120 passed**.
- Limitations: verification is automated offscreen Qt with fake LM Studio, monitor, and audio backends. Live visual review on the target display, real microphone/Whisper/SAPI playback, and live LM Studio generation were not exercised.

## V2.0.5.3 — Integration Testing and Monitoring Fix

- Fixed a V2.0.5.2 integration regression: hiding/minimizing the window paused the hardware monitor, which could stop essential CPU/RAM/GPU polling during active inference, transcription, or other background work. `HardwareMonitor` now polls for the full application lifetime; only the visual telemetry refresh timer and the core animation timer suspend while hidden/minimized. `get_system_status` and resource/thermal safety checks continue to receive fresh metrics.
- Hardened shutdown: startup model discovery now uses an owned single-shot timer that is stopped on close, model refresh/callbacks return after close begins, and the final close path stops telemetry, stream-flush and close-poll timers before stopping the monitor and closing storage. Active inference and voice work still cancel and drain during shutdown.
- Closed Settings dialog test/benchmark workers on Cancel/Save and prevented repeated benchmark clicks from spawning duplicate workers.
- Added automated offscreen integration regression coverage (`tests/test_integration.py`) for text/reasoning/model switching, cancellation and TTS lifecycle, microphone/transcription cancel-and-recovery, hidden/minimized background inference with live monitoring, Standard/Compact/Immersive switching, all four themes, fullscreen/minimize/restore/shutdown cleanup, memory retrieval, Native/Adaptive/Strict resource-mode forwarding, permissioned tool approval and denial, early shutdown before delayed discovery, and duplicate timer/worker checks.
- Verification: **117 passed** with `pytest -q`. These tests use an offscreen Qt platform and fake LM Studio, monitor, and audio backends to verify wiring and lifecycle. Live LM Studio inference, real hardware temperature/GPU counters, physical microphone/Whisper/SAPI audio, and actual display/compositor behavior on the target Victus 15 were not exercised. The known immersive user-prompt display bug was left for a subsequent UI fix.

## V2.0.5.2 — Resource Optimization

- Reduced per-frame paint work by caching label/activity fonts, activity font metrics, theme colors, and the elided subtitle keyed by subtitle/width. The 120-sample diagnostic buffers remain bounded and unchanged.
- Removed unnecessary repaints/cache invalidations: identical `set_theme`, particle, transition and audio settings are now no-ops; the core animation timer starts only when shown and stops when hidden or minimized; unopened Settings appearance previews no longer run an animation timer.
- Paused the main telemetry timer and hardware monitor polling while the window is hidden/minimized, with an immediate refresh on restore. Hidden Compact/Immersive telemetry widgets skip updates; telemetry gauges skip unchanged label text, progress values and repeated stylesheet reloads. Settings appearance previews reuse the existing stylesheet/text when only unrelated values change.
- Preserved Native/Adaptive/Strict resource management, 30/60 FPS `Qt.PreciseTimer` behavior, animation transitions, and existing functionality. The known immersive user-prompt display bug was left untouched.
- Verification: **110 passed** (baseline 106). Equivalent offscreen core benchmark (180 dots, 2 s × 3 median, JARVIS): 30 FPS paint duration **0.799 → 0.751 ms** avg / **0.946 → 0.877 ms** p95, frame interval **33.01 → 32.99 ms** avg / **33.78 → 33.84 ms** p95, 0 missed deadlines, ~30.3 paint events/s; 60 FPS paint duration **0.752 → 0.718 ms** avg / **0.875 → 0.827 ms** p95, frame interval **17.01 → 16.99 ms** avg / **17.84 → 17.79 ms** p95, 0 missed deadlines, ~58.8–58.9 paint events/s. Process RAM was effectively unchanged (~45 MB); core-sample CPU medians were noisy (30 FPS 4.7% → 3.1%, 60 FPS 4.7% → 4.7%).
- Limitations: these are software/offscreen paint-event measurements, not displayed FPS or target Victus 15 hardware behavior. The active-core sample does not capture idle savings from paused hidden/minimized telemetry; hidden-window savings were verified structurally by regression tests.

## V2.0.5.1 — Rendering Diagnostics

- Extended the existing Performance Diagnostics tab with measured Qt paint-event frequency, average/p95 frame intervals, average/p95 paint duration, missed frame deadlines, and application CPU/RAM usage. Paint-event frequency is explicitly labeled as paint events, not displayed/compositor FPS; displayed FPS is reported as not measured.
- Reused the core widget's existing paint path and bounded 120-sample deques, and the existing 1 Hz hardware monitor/telemetry timer for process CPU and resident RAM. No new timers or threads were added. Switching configured rates clears stale frame samples and resets the interval clock.
- Added 30/60 FPS regression coverage and switched the core timer to `Qt.PreciseTimer`; the default coarse timer rounded the 33 ms/30 FPS interval to roughly 47 ms on this Windows host. Adaptive pressure throttling to 5 FPS and recovery remain unchanged. The known immersive user-prompt display bug was left untouched.
- Verification: **106 passed** (baseline 102). Offscreen Qt 2.5 s samples on this host: 30 FPS configured — 30.3 paint events/s, 32.99 ms avg / 33.66 ms p95 interval, 0.797 ms avg / 0.944 ms p95 paint, 0/75 missed deadlines, ~2.5% app CPU, ~44.1 MB RAM; 60 FPS configured — 58.8 paint events/s, 17.00 ms avg / 17.82 ms p95 interval, 0.776 ms avg / 0.910 ms p95 paint, 0/120 missed deadlines, ~5.6% app CPU, ~44.3 MB RAM.
- Limitations: these are software/offscreen paint-event measurements, not displayed FPS or live compositor behavior on the target Victus 15. Missed deadlines use a 15% scheduling tolerance above the configured frame period and reflect the bounded recent window only.

## V2.0.4.3 — Immersive Core Render Fix

- Fixed the missing animated AI core in Immersive mode. `_move_core_to_immersive` passed `Qt.AlignCenter` as an alignment flag to `QHBoxLayout.addWidget`. Qt interprets an alignment flag on `addWidget` as "use this widget's preferred size and center it" — overriding the `Expanding` size policy — so with `setMinimumSize(0, 0)` and no custom `sizeHint`, the layout collapsed the core to 0×0 pixels and nothing painted. The fix removes the `Qt.AlignCenter` flag from `addWidget` (the `Expanding` policy now fills the slot as intended) and sets `minimumSize(120, 120)` so the layout always has a floor to work with on small windows.
- Added `sizeHint()` to `AICoreWidget` returning `260×260` so layout managers always have a sensible preferred size for geometry passes, regardless of minimum constraints.
- Updated the existing small-window immersive layout test to assert the correct nonzero minimum (the previous assertion of `== 0` was testing the broken behaviour).
- Added a new regression test `test_immersive_core_slot_layout_does_not_collapse_core_to_zero` that directly guards against this collapse. Full suite: **102 passed**.

## V2.0.4.2 — Immersive Interface

- Added a visible Standard / Compact / Immersive selector. Standard keeps the desktop layout; Compact narrows the history sidebar and hides secondary telemetry; Immersive centers the existing animated core and keeps activity, active model, transcript/latest response, and the existing input, microphone, speaker, reasoning and stop controls available. The same core, dock and telemetry widgets are reparented between layouts, so switching modes does not create additional renderers or audio streams and retains conversation/widget state.
- Added F11 fullscreen toggle and Escape behavior: Escape leaves fullscreen first, then returns from Immersive to the prior Standard or Compact mode. Interface mode and optional immersive telemetry visibility persist through the existing local config store. All four themes continue to style the shared core and immersive page.
- Added regression checks for mode switching and restoration, widget identity during generating/recording/speaking states, telemetry movement, theme switching, small-window core sizing, fullscreen/Escape behavior, invalid-mode fallback and config persistence. Full suite: **101 passed**.
- Generated static layout previews: `interface_preview_standard.png`, `interface_preview_compact.png` and `interface_preview_immersive.png`.
- Offscreen Qt core render sample: 120 render calls in **0.0614 s**, **0.512 ms average per call** (about **1955 calls/s**). This is a software render-call measurement, not displayed FPS or end-to-end application performance. Live visual review, fullscreen/compositor behavior, small-window usability and 30/60 FPS/CPU behavior on the Windows 11 Victus 15 remain unverified. The transcript preview is bounded to the latest input, and no live device-specific telemetry layout has been measured.

## V2.0.4.1 — Dynamic Theme Engine

- Added centralized ASTER (violet/blue), JARVIS (cyan/ice blue), ULTRON (crimson/graphite) and MATRIX (emerald/black) semantic palettes, including separate warning/error surfaces and text colors. Invalid theme keys fall back to JARVIS. The header theme button now cycles through all four.
- Added a dedicated Appearance settings tab with live preview, optional custom `#RRGGBB` accent, core glow intensity, interface corner radius and reset-to-default controls. Preferences persist through the existing config store. Custom accent button text selects the stronger black/white contrast. Theme application updates the core sprite cache, chat/reasoning bubbles, telemetry, settings, Memory Vault and dialogs; cached sprites rebuild only when theme/glow appearance changes.
- Kept the existing Cartesian renderer, animation/audio reactivity, reduced motion, resource throttling and hidden suspension. Stylesheet updates occur on appearance changes, not animation frames.
- Generated static previews: `theme_preview_aster.png`, `theme_preview_jarvis.png`, `theme_preview_ultron.png` and `theme_preview_matrix.png`.
- Added regression tests for all palettes, invalid fallback, custom accents, preview/reset, persistence and switching themes during active animation. Full suite: **95 passed**.
- Offscreen Qt core renders measured **0.558 ms** (ASTER), **0.563 ms** (JARVIS), **0.562 ms** (ULTRON) and **0.598 ms** (MATRIX) average per render over 60 calls per palette. This is software/offscreen render timing, not displayed FPS or target-device performance. Contrast and live visual quality still need review on Windows 11 at normal display scaling.

## V2.0.3 — Real-Time Audio Reactivity

- Reused the existing Sounddevice capture callback to calculate microphone RMS and peak scalars. A locked, single-value mailbox keeps only the latest pair; the existing sample buffer remains solely for transcription. GUI polling occurs through the core's existing timer, so callbacks never update widgets and polling suspends with hidden/minimized rendering. Level and diagnostics callbacks are rate-limited.
- Added a configurable microphone-reactivity toggle, sensitivity/noise floor, animation intensity and attack/release smoothing. During recording, measured amplitude drives modest dot brightness, ripple intensity and matrix expansion. Silence decays smoothly; cancellation, errors, disabled reactivity and missing devices clear the level. Reduced motion caps the expansion effect.
- Inspected the SAPI path: Windows speech runs in a PowerShell `System.Speech.Synthesis.SpeechSynthesizer` process and reports start/completion/errors, but no playback amplitude. Speaking therefore keeps its procedural pulse and identifies it as simulated in the activity subtitle. No system audio capture or dependency was added.
- Added tests for synthetic microphone RMS/peak, silence, clipping, sensitivity, smoothing, cancellation/reset, unavailable SAPI amplitude, missing devices, thread-safe latest-value handoff, hidden polling suspension and settings. Full suite: **91 passed**.
- Offscreen Qt sample while recording: 180 renders took **0.0923 s** (**1949.3 calls/s**, **0.513 ms average call**); paint diagnostics reported **0.490 ms average** and **0.656 ms p95**. This does not measure displayed animation FPS, audio device behavior, or performance during live inference on the Victus 15. Live microphone and SAPI playback verification remain pending.

## V2.0.2 — Smooth Neural State Transitions

- Kept the fixed Cartesian circular dot matrix, cached sprites and lookup-driven wave fields. Added distinct startup centre illumination, standby breathing, listening ripples, transcription scans, model-loading orbit, processing diagonals, reasoning cross-waves, generating flow, speaking pulse, red error pulse and dim offline pulse.
- Added elapsed-time smoothstep transitions (500 ms default, configurable in Settings), including retargeting from the current visual state when an activity is interrupted. Brightness, wave intensity/speed, accent colour and dot-size buckets transition together. Reduced motion lowers wave speed/intensity and breathing.
- Connected labels and animation to application stages. Ordinary inference is PROCESSING; REASONING is shown only after the reasoning stream emits content. Generation, model loading, voice stages and offline status have separate labels. Recoverable inference, voice and speech errors show an error pulse, then return to standby after 2.2 seconds unless another state has taken over.
- Added regression tests for all state profiles, interrupted transitions, reduced motion, settings persistence, existing 100 ms clamping, hidden suspension and FPS controls. Full suite: **83 passed**.
- Offscreen Qt measurement on this host: 180 widget render calls took **0.0891 s** (**2019.5 render calls/s**, **0.495 ms average call**); paint diagnostics over the sample reported **0.469 ms average** and **0.571 ms p95**. These are software/offscreen paint timings, not displayed FPS. Live visual quality, actual 30/60 FPS compositor behavior, and CPU usage during inference/transcription on the Victus 15 remain unverified.

## V2.0.1.7 — Circular 2D Dot Matrix

- Replaced spherical/Fibonacci projection with a uniform precomputed Cartesian grid clipped to a circle. Geometry stays fixed; coordinated LUT-driven radial/diagonal waves animate brightness with a nonzero dot floor. Radial depth changes sprite brightness subtly, without 3D rotation or per-frame gradients.
- Preserved cached sprites, responsive size, configurable count/size/glow/speed, elapsed-time clamp, activity-linked motion, 30/60 FPS, hidden suspension and adaptive throttling.
- Tests: **78 passed**, including updated full-circle and fixed-geometry coverage. Generated `dot_matrix_2d_preview.png`.
- Offscreen Qt `QPixmap.render` measurement on this host: 180 renders in 0.124 s, about **1456 render calls/s** and **0.69 ms mean render-call time**. This is software/offscreen render timing only, not displayed FPS, animation smoothness, or Victus 15 hardware performance. Paint/compositor behavior under live inference remains unverified.

## V2.0.1.6 — Status-Synchronized Core Motion

- Core state and subtitle updates now select motion targets for standby, reasoning/loading, transmitting, recording/transcription, speaking and error activity. Wave speed/intensity, sphere rotation and breathing cadence interpolate over time rather than switching abruptly.
- Kept the 100 ms elapsed-time clamp, cached Fibonacci point subsets, lookup-table waves, cached sprite table, lower-left layout, 30/60 FPS selection, hidden/minimized suspension and adaptive pressure throttling.
- Added regression coverage showing streaming and transcription choose different profiles and transitions interpolate smoothly. Full suite: **78 passed**.
- Live visual feel and paint/compositor/CPU smoothness during real inference or transcription on the Victus 15 remain unverified. State-linked motion is intentionally subtle and limited to the existing rendering engine.

## V2.0.1.5 — Animation Smoothness and Activity Readability

- Precomputed a 256-entry wave lookup table and cached active full-sphere point subsets by configured dot count. Cached sprite tables are reused until settings/theme changes, removing per-dot sine evaluation, repeated subset allocation and per-frame sprite-key construction.
- Clamped elapsed animation deltas to 100 ms so delayed UI ticks do not cause large phase jumps. Added explicit RECORDING, PREPARING AUDIO, LOADING WHISPER and TRANSCRIBING state labels; activity subtitles are elided to fit while remaining readable at the configured throttled cadence.
- Existing left-sidebar placement, 30/60 FPS settings, hidden/minimized suspension and adaptive pressure throttling remain unchanged.
- Full tests: **77 passed**. Victus 15 smoothness and paint/compositor/CPU behavior during live inference and transcription remain unverified; lookup/precompute changes reduce work but are not a real-hardware performance claim.

## V2.0.1.4 — Left Core Layout

- Moved the core below conversation history in the left sidebar and sized it to a 216 px minimum width with a 210–236 px height range. This removes it from the central transcript stack, giving chat history its full central width and leaving the input dock full-width and unobstructed.
- Core radius scales from the widget's available dimensions; existing full-sphere sampling, cached sprites, settings, active-response state hooks, 30/60 FPS and adaptive throttling are preserved.
- Tests: **76 passed**, including responsive core-radius bounds. Live visual layout at multiple Victus 15 window sizes and actual paint/compositor FPS remain unverified.

## V2.0.1.3 — Full Sphere and Rendering Diagnostics

- Fixed the crescent: the renderer previously sliced the Fibonacci list in z-sorted order, selecting only a north-pole cap at lower particle counts. It now evenly samples the full 360-degree sphere for every supported count.
- Kept points inside a responsive circular boundary and dims the far hemisphere rather than removing it. Cached sprites remain reused; motion and coordinated wave luminance remain elapsed-time-driven. Hidden/minimized widgets stop their timer; configured 30/60 FPS and adaptive pressure throttling remain.
- Rendering diagnostics report configured FPS, measured paint-event FPS, average and p95 paint time, and active dots. Paint-event timing is not the same as end-to-end compositor presentation timing.
- Tests: **75 passed**, including full-hemisphere sampling, 24-angle projected bounds, and hidden-widget timer suspension. Generated `dot_matrix_full_0.png`, `dot_matrix_full_1.png`, and `dot_matrix_full_2.png` offscreen.
- Victus 15 visual quality and actual 30/60 FPS performance remain unverified on hardware. Unit tests and static previews do not establish smooth real-world animation.

## V2.0.1.1 — Dot Matrix Rendering Correction

- Replaced the one-hemisphere disk projection with 512 precomputed Fibonacci-sphere points covering both hemispheres. Rotation now projects both front and back surfaces, with subdued back-side shading and stable organized coverage.
- Cached reusable dot sprites by depth/glow/color/size and removed per-dot gradient creation. Added lightweight measured configured/actual FPS, average frame time, p95 frame time, and active-dot diagnostics.
- Preserved 30/60 FPS configuration, 30 FPS default, frame-time-independent motion, hidden/minimized suspension, and adaptive pressure throttling. No heavy graphics dependency was added.
- Verification: full suite **73 passed**. Generated `dot_matrix_angle_0.png`, `dot_matrix_angle_1.png`, and `dot_matrix_angle_2.png` using Qt offscreen rendering. These are static multi-angle previews, not performance benchmarks. Target-device rendering performance remains unverified.

## V2.0.1 — Neural Particle Rendering Engine

- Added deterministic, procedural spherical particle projection to the existing QPainter core: 3D rotation/depth shading, breathing scale and configurable particle count, size, glow, rotation speed, and 30/60 FPS setting. Animation motion uses elapsed time and scales to widget dimensions.
- Hidden/minimized rendering suspension and V1.3.4 adaptive thermal/memory throttling remain active; pressure throttles to 5 FPS and recovery restores the configured 30/60 FPS rate. No graphics dependency was added.
- Added a Qt regression test for particle bounds and 30/60 FPS timer configuration. Full test suite: **71 passed**.
- Rendering FPS/CPU/RAM were not benchmarked on target hardware; the configured cadence is not a claim of achieved frame rate. Existing legacy orbit/ring shapes remain layered with the particle sphere. No audio reactions or themes were added.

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
