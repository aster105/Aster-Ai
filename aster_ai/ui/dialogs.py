"""Settings, Manual Model Selection, Memory Manager, and Explicit Permission dialogs."""

from __future__ import annotations

import copy
import json
import threading
import time
from typing import Callable, List

from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QColorDialog,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..config import ROLE_LABELS, AppConfig
from ..llm_client import ModelInfo, reasoning_options_for_model
from ..memory import SemanticMemory
from ..tools import ToolCallRequest
from ..voice import VoiceCapabilities, VoiceEngine, VoiceOperationCancelled, VoiceSignalBridge
from ..performance import DIAGNOSTICS, temperature_readings, benchmark_prompt
from .theme import THEMES, ThemePalette, build_stylesheet, get_theme, valid_custom_accent
from .core_widget import AICoreWidget


class _VoiceTaskWorker(QThread):
    finished_text = Signal(str)
    progress_text = Signal(str)
    metrics_data = Signal(object)

    def __init__(self, task: Callable[[Callable[[str], None], Callable[[dict], None], threading.Event], str], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._task = task
        self.cancel_event = threading.Event()

    def run(self) -> None:
        try:
            result = self._task(self.progress_text.emit, self.metrics_data.emit, self.cancel_event)
        except VoiceOperationCancelled as exc:
            result = f"Voice operation cancelled after the current native operation returned: {exc}"
        except Exception as exc:
            result = f"Voice task failed: {type(exc).__name__}: {exc}"
        self.finished_text.emit(result)


class _BenchmarkWorker(QThread):
    result_text = Signal(str)
    def __init__(self, client, model, profiles, parent=None):
        super().__init__(parent); self.client=client; self.model=model; self.profiles=profiles
        self.cancel_event=threading.Event()
    def run(self):
        results=[]
        try:
            for profile in self.profiles:
                if self.cancel_event.is_set(): break
                info=next((m for m in self.client.discover_models() if m.id==self.model), None)
                if info and info.loaded: self.client.unload_model(info)
                load_start=time.perf_counter()
                self.client.ensure_single_llm_loaded(self.model, context_length={"eco":2048,"balanced":4096,"performance":6144}[profile])
                cold_load=(time.perf_counter()-load_start)*1000
                cold=benchmark_prompt(self.client,self.model,"Reply with exactly: ASTER benchmark sample.",self.cancel_event)
                warm=benchmark_prompt(self.client,self.model,"Reply with exactly: ASTER benchmark sample.",self.cancel_event)
                results.append(f"{profile}: cold load {cold_load:.0f} ms; cold first token {cold['first_token_ms']}; warm first token {warm['first_token_ms']}; cold/warm total {cold['total_ms']:.0f}/{warm['total_ms']:.0f} ms; estimated generation {cold['generation_tps_estimate']:.1f}/{warm['generation_tps_estimate']:.1f} tokens/s; RAM peak {max(cold['ram_peak_gb'],warm['ram_peak_gb']):.2f} GB; VRAM unavailable unless live counter is collected.")
            self.result_text.emit("\n".join(results) if results else "Benchmark cancelled.")
        except Exception as exc: self.result_text.emit(f"Benchmark failed: {type(exc).__name__}: {exc}")


class SettingsDialog(QDialog):
    """Tabbed configuration dialog covering LM Studio, routing, memory, voice, and safety."""

    def __init__(
        self,
        config: AppConfig,
        discovered_models: List[ModelInfo],
        voice: VoiceEngine | VoiceCapabilities,
        theme: ThemePalette,
        parent: QWidget | None = None,
        client=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("ASTER AI — Settings & Model Control")
        self.resize(620, 520)
        self._cfg = copy.deepcopy(config)
        self._models = discovered_models
        self._theme = theme
        self._client = client
        self._voice = voice if isinstance(voice, VoiceEngine) else None
        voice_caps = voice.capabilities if isinstance(voice, VoiceEngine) else voice
        self._voice_workers: list[_VoiceTaskWorker] = []
        self._pending_model_paths = dict(self._cfg.stt_model_paths)
        self._pending_voice_reasoning_preferences = dict(self._cfg.reasoning_voice_preferences)

        layout = QVBoxLayout(self)
        tabs = QTabWidget()
        tabs.addTab(self._build_models_tab(), "Connection & Models")
        tabs.addTab(self._build_appearance_tab(), "Appearance")
        tabs.addTab(self._build_routing_tab(), "Routing & Context")
        tabs.addTab(self._build_memory_tab(), "Semantic Memory")
        tabs.addTab(self._build_voice_safety_tab(voice_caps), "Voice & Safety")
        tabs.addTab(self._build_voice_diagnostics_tab(), "Voice Diagnostics")
        tabs.addTab(self._build_performance_tab(), "Performance Diagnostics")
        layout.addWidget(tabs)
        self._refresh_appearance_preview()

        btns = QHBoxLayout()
        btns.addStretch()
        btn_cancel = QPushButton("Cancel")
        btn_cancel.clicked.connect(self.reject)
        btn_save = QPushButton("Save Settings")
        btn_save.setObjectName("PrimaryBtn")
        btn_save.clicked.connect(self._on_save)
        btns.addWidget(btn_cancel)
        btns.addWidget(btn_save)
        layout.addLayout(btns)

    def _llm_models(self) -> List[ModelInfo]:
        return [m for m in self._models if not m.is_embedding]

    def _emb_models(self) -> List[ModelInfo]:
        return [m for m in self._models if m.is_embedding]

    def _build_performance_tab(self) -> QWidget:
        w = QWidget(); layout = QVBoxLayout(w)
        self.txt_performance = QPlainTextEdit(); self.txt_performance.setReadOnly(True)
        layout.addWidget(self.txt_performance)
        self.sp_thermal_warning = QDoubleSpinBox(); self.sp_thermal_warning.setRange(60, 110)
        self.sp_thermal_warning.setSuffix(" °C"); self.sp_thermal_warning.setValue(self._cfg.thermal_warning_c)
        layout.addWidget(QLabel("Temperature warning threshold")); layout.addWidget(self.sp_thermal_warning)
        btn = QPushButton("Refresh diagnostics and sensors")
        btn.clicked.connect(self._refresh_performance); layout.addWidget(btn)
        self.cb_benchmark_model = QComboBox()
        for model in self._llm_models(): self.cb_benchmark_model.addItem(model.short_label, model.id)
        layout.addWidget(self.cb_benchmark_model)
        self.cb_benchmark_profiles = QComboBox()
        self.cb_benchmark_profiles.addItem("Current profile", "current")
        self.cb_benchmark_profiles.addItem("Compare Eco / Balanced / Performance", "all")
        layout.addWidget(self.cb_benchmark_profiles)
        self.btn_benchmark = QPushButton("Run cold / warm benchmark")
        self.btn_benchmark.clicked.connect(self._run_benchmark); layout.addWidget(self.btn_benchmark)
        self.btn_benchmark_cancel = QPushButton("Cancel benchmark")
        self.btn_benchmark_cancel.clicked.connect(self._cancel_benchmark); layout.addWidget(self.btn_benchmark_cancel)
        self.txt_benchmark = QPlainTextEdit(); self.txt_benchmark.setReadOnly(True); layout.addWidget(self.txt_benchmark)
        self._refresh_performance()
        return w

    def _run_benchmark(self) -> None:
        if not self._client or not self.cb_benchmark_model.currentData():
            self.txt_benchmark.setPlainText("Connect to LM Studio and select an installed model first."); return
        existing = getattr(self, "_benchmark_worker", None)
        if existing is not None and existing.isRunning():
            return
        profiles = ["eco", "balanced", "performance"] if self.cb_benchmark_profiles.currentData()=="all" else [self._cfg.performance_profile]
        self._benchmark_worker = _BenchmarkWorker(self._client, str(self.cb_benchmark_model.currentData()), profiles, self)
        self._benchmark_worker.result_text.connect(self.txt_benchmark.setPlainText)
        self._benchmark_worker.start()

    def _cancel_benchmark(self) -> None:
        worker = getattr(self, "_benchmark_worker", None)
        if worker and worker.isRunning(): worker.cancel_event.set()

    def _refresh_performance(self) -> None:
        sensors = temperature_readings()
        monitor = getattr(self.parent(), "monitor", None)
        if monitor is not None:
            stats = monitor.snapshot()
            DIAGNOSTICS.update(app_cpu_percent=stats.app_cpu_percent, app_ram_mb=stats.app_ram_mb)
        rendered = DIAGNOSTICS.render()
        rendered += "\nTemperature sensors (psutil): " + ", ".join(
            f"{name}: {value:.1f} °C (measured)" if value is not None else f"{name}: unavailable"
            for name, value in sensors.items()
        )
        core = getattr(self.parent(), "core_widget", None)
        if core is not None:
            d = core.render_diagnostics()
            rendered += (
                "\n\nRendering diagnostics (measured; paint events are not displayed FPS):\n"
                f"Configured FPS: {d['configured_fps']}\n"
                f"Paint-event frequency: {d['paint_event_hz']:.1f} Hz (Qt paint events; not displayed/compositor FPS)\n"
                "Displayed FPS: not measured\n"
                f"Average frame interval: {d['average_frame_interval_ms']:.2f} ms\n"
                f"95th percentile frame interval: {d['p95_frame_interval_ms']:.2f} ms\n"
                f"Average paint duration: {d['average_paint_ms']:.2f} ms\n"
                f"95th percentile paint duration: {d['p95_paint_ms']:.2f} ms\n"
                f"Missed frame deadlines: {d['missed_deadlines']} / {d['frame_interval_samples']} "
                f"({d['missed_deadline_percent']:.1f}% over {d['missed_deadline_threshold_ms']:.1f} ms)\n"
                f"Active dots: {d['active_dots']}"
            )
        else:
            rendered += "\n\nRendering diagnostics: unavailable until attached to the main window."
        self.txt_performance.setPlainText(rendered)

    def _build_models_tab(self) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)
        form.setContentsMargins(16, 16, 16, 16)
        form.setSpacing(10)

        self.ed_url = QLineEdit(self._cfg.lm_studio_url)
        form.addRow("LM Studio URL (localhost only):", self.ed_url)

        self.chk_single_llm = QCheckBox(
            "Load only ONE large language model at a time (recommended for 4GB VRAM / 8GB RAM)"
        )
        self.chk_single_llm.setChecked(self._cfg.single_llm_mode)
        form.addRow("", self.chk_single_llm)

        self.chk_auto_load = QCheckBox("Automatically load/unload models via LM Studio API")
        self.chk_auto_load.setChecked(self._cfg.auto_load_models)
        form.addRow("", self.chk_auto_load)

        self.chk_auto_route = QCheckBox("Enable automatic intent-based model routing")
        self.chk_auto_route.setChecked(self._cfg.auto_route)
        form.addRow("", self.chk_auto_route)

        self.cb_manual_model = QComboBox()
        self.cb_manual_model.addItem("(None — use auto routing)", "")
        for m in self._llm_models():
            tag = f"{m.display_name} [{m.size_gb:.1f} GB]" if m.size_bytes else m.id
            self.cb_manual_model.addItem(tag, m.id)
        midx = self.cb_manual_model.findData(self._cfg.manual_model_id)
        if midx >= 0:
            self.cb_manual_model.setCurrentIndex(midx)
        form.addRow("Manual Locked Model:", self.cb_manual_model)

        self.role_combos: dict[str, QComboBox] = {}
        for role, label in ROLE_LABELS.items():
            cb = QComboBox()
            cb.addItem("Auto-detect from installed models", "")
            pool = self._emb_models() if role.startswith("embedding") else self._llm_models()
            for m in pool:
                cb.addItem(f"{m.id}", m.id)
            cur = self._cfg.role_overrides.get(role, "")
            if cur:
                ridx = cb.findData(cur)
                if ridx >= 0:
                    cb.setCurrentIndex(ridx)
            self.role_combos[role] = cb
            form.addRow(f"{label}:", cb)

        return w

    def _build_appearance_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        form = QFormLayout()
        form.setSpacing(9)
        self.cb_appearance_theme = QComboBox()
        for key, palette in THEMES.items():
            self.cb_appearance_theme.addItem(palette.display_name, key)
        index = self.cb_appearance_theme.findData(self._cfg.theme)
        self.cb_appearance_theme.setCurrentIndex(index if index >= 0 else self.cb_appearance_theme.findData("jarvis"))
        form.addRow("Theme:", self.cb_appearance_theme)

        accent_row = QHBoxLayout()
        self.ed_custom_accent = QLineEdit(self._cfg.custom_accent_color)
        self.ed_custom_accent.setPlaceholderText("Theme default (or #RRGGBB)")
        self.btn_pick_accent = QPushButton("Choose Color")
        self.btn_pick_accent.clicked.connect(self._pick_custom_accent)
        accent_row.addWidget(self.ed_custom_accent, 1)
        accent_row.addWidget(self.btn_pick_accent)
        form.addRow("Custom accent:", accent_row)

        self.sp_core_glow = QDoubleSpinBox()
        self.sp_core_glow.setRange(0.0, 2.0)
        self.sp_core_glow.setSingleStep(.1)
        self.sp_core_glow.setValue(self._cfg.core_glow_intensity)
        form.addRow("Core glow intensity:", self.sp_core_glow)
        self.sp_corner_radius = QSpinBox()
        self.sp_corner_radius.setRange(4, 24)
        self.sp_corner_radius.setValue(self._cfg.interface_corner_radius)
        form.addRow("Interface corner radius:", self.sp_corner_radius)
        layout.addLayout(form)

        self.appearance_preview = QFrame()
        self.appearance_preview.setObjectName("Card")
        preview_layout = QHBoxLayout(self.appearance_preview)
        preview_layout.setContentsMargins(10, 8, 10, 8)
        self.appearance_preview_core = AICoreWidget(self._theme, self.appearance_preview)
        self.appearance_preview_core.setMinimumWidth(178)
        self.appearance_preview_core.set_particle_settings(96, 1.6, True, 18, 12)
        self.appearance_preview_core.set_state("standby", "Live appearance preview")
        self.preview_statuses = QLabel("Accent preview\nWarning sample\nError sample")
        self.preview_statuses.setWordWrap(True)
        preview_layout.addWidget(self.appearance_preview_core)
        preview_layout.addWidget(self.preview_statuses, 1)
        layout.addWidget(self.appearance_preview)

        self.btn_reset_appearance = QPushButton("Reset appearance defaults")
        self.btn_reset_appearance.clicked.connect(self._reset_appearance)
        layout.addWidget(self.btn_reset_appearance)
        layout.addStretch(1)
        self.cb_appearance_theme.currentIndexChanged.connect(self._refresh_appearance_preview)
        self.ed_custom_accent.textChanged.connect(self._refresh_appearance_preview)
        self.sp_core_glow.valueChanged.connect(self._refresh_appearance_preview)
        self.sp_corner_radius.valueChanged.connect(self._refresh_appearance_preview)
        return page

    def _pick_custom_accent(self) -> None:
        initial = get_theme(self.cb_appearance_theme.currentData(), valid_custom_accent(self.ed_custom_accent.text())).accent
        selected = QColorDialog.getColor(QColor(initial), self, "Choose custom accent color")
        if selected.isValid():
            self.ed_custom_accent.setText(selected.name().upper())

    def _refresh_appearance_preview(self, *_args) -> None:
        key = self.cb_appearance_theme.currentData() or "jarvis"
        accent = valid_custom_accent(self.ed_custom_accent.text())
        palette = get_theme(str(key), accent)
        previous = getattr(self, "_appearance_preview_theme", None)
        self._appearance_preview_theme = palette
        self._theme = palette
        radius = self.sp_corner_radius.value()
        stylesheet_key = (palette, radius)
        if stylesheet_key != getattr(self, "_preview_stylesheet_key", None):
            self._preview_stylesheet_key = stylesheet_key
            self.setStyleSheet(build_stylesheet(palette, radius))
        if hasattr(self, "appearance_preview_core"):
            self.appearance_preview_core.set_theme(palette)
            self.appearance_preview_core.set_appearance_settings(self.sp_core_glow.value())
        if hasattr(self, "preview_statuses") and palette != previous:
            self.preview_statuses.setTextFormat(Qt.RichText)
            self.preview_statuses.setText(
                f'<span style="color:{palette.accent_bright}">Accent preview</span><br>'
                f'<span style="color:{palette.warn}">Warning sample</span><br>'
                f'<span style="color:{palette.danger}">Error sample</span>'
            )
        if hasattr(self, "safety_note"):
            self.safety_note.setStyleSheet(
                f"color: {palette.warn_text}; background: {palette.warn_bg}; padding: 6px; "
                f"border-radius: {max(2, round(radius*.3))}px; font-size: 11px;"
            )

    def _reset_appearance(self) -> None:
        self.cb_appearance_theme.setCurrentIndex(self.cb_appearance_theme.findData("jarvis"))
        self.ed_custom_accent.clear()
        self.sp_core_glow.setValue(1.0)
        self.sp_corner_radius.setValue(10)
        self._refresh_appearance_preview()

    def _build_routing_tab(self) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)
        form.setContentsMargins(16, 16, 16, 16)
        form.setSpacing(10)

        self.sp_ctx = QSpinBox()
        self.sp_ctx.setRange(512, 32768)
        self.sp_ctx.setSingleStep(512)
        self.sp_ctx.setValue(self._cfg.context_length)
        form.addRow("Default Context Length (tokens):", self.sp_ctx)

        self.cb_performance = QComboBox()
        for label, value in (("Eco", "eco"), ("Balanced (default)", "balanced"), ("Performance", "performance")):
            self.cb_performance.addItem(label, value)
        profile_index = self.cb_performance.findData(self._cfg.performance_profile)
        self.cb_performance.setCurrentIndex(max(0, profile_index))
        self.cb_performance.setToolTip("Sets conservative context, indexing, animation and model-retention policies.")
        form.addRow("Performance profile:", self.cb_performance)
        self.cb_anim_fps = QComboBox(); self.cb_anim_fps.addItem("30 FPS (default)",30); self.cb_anim_fps.addItem("60 FPS",60)
        self.cb_anim_fps.setCurrentIndex(1 if self._cfg.animation_fps == 60 else 0)
        form.addRow("Core animation rate:", self.cb_anim_fps)
        self.sp_particles = QSpinBox(); self.sp_particles.setRange(24,512); self.sp_particles.setValue(self._cfg.particle_count)
        form.addRow("Particle count:", self.sp_particles)
        self.sp_particle_size = QDoubleSpinBox(); self.sp_particle_size.setRange(.5,6); self.sp_particle_size.setSingleStep(.25); self.sp_particle_size.setValue(self._cfg.particle_size)
        form.addRow("Particle size:", self.sp_particle_size)
        self.chk_particle_glow = QCheckBox("Particle glow"); self.chk_particle_glow.setChecked(self._cfg.particle_glow); form.addRow("",self.chk_particle_glow)
        self.sp_particle_speed = QDoubleSpinBox(); self.sp_particle_speed.setRange(1,90); self.sp_particle_speed.setValue(self._cfg.particle_rotation_speed)
        form.addRow("Rotation speed:",self.sp_particle_speed)
        self.sp_transition = QSpinBox(); self.sp_transition.setRange(0, 3000); self.sp_transition.setSingleStep(50)
        self.sp_transition.setSuffix(" ms"); self.sp_transition.setValue(self._cfg.animation_transition_ms)
        self.sp_transition.setToolTip("Time used to ease between core activity patterns. Default: 500 ms.")
        form.addRow("Core state transition:", self.sp_transition)
        self.chk_reduced_motion = QCheckBox("Reduced motion"); self.chk_reduced_motion.setChecked(self._cfg.animation_reduced_motion)
        self.chk_reduced_motion.setToolTip("Reduces wave intensity and speed while keeping activity states visible.")
        form.addRow("", self.chk_reduced_motion)
        self.chk_audio_reactivity = QCheckBox("Microphone audio reactivity")
        self.chk_audio_reactivity.setChecked(self._cfg.audio_reactivity_enabled)
        self.chk_audio_reactivity.setToolTip("Use live microphone RMS/peak levels while recording. SAPI speaking animation remains procedural.")
        form.addRow("", self.chk_audio_reactivity)
        self.sp_mic_sensitivity = QSpinBox(); self.sp_mic_sensitivity.setRange(0, 100)
        self.sp_mic_sensitivity.setValue(self._cfg.microphone_sensitivity)
        self.sp_mic_sensitivity.setToolTip("Higher sensitivity lowers the noise floor. 50 is a balanced default.")
        form.addRow("Microphone sensitivity:", self.sp_mic_sensitivity)
        self.sp_audio_intensity = QDoubleSpinBox(); self.sp_audio_intensity.setRange(0.0, 2.0)
        self.sp_audio_intensity.setSingleStep(.1); self.sp_audio_intensity.setValue(self._cfg.audio_animation_intensity)
        form.addRow("Audio animation intensity:", self.sp_audio_intensity)
        self.sp_audio_smoothing = QSpinBox(); self.sp_audio_smoothing.setRange(20, 600)
        self.sp_audio_smoothing.setSingleStep(20); self.sp_audio_smoothing.setSuffix(" ms")
        self.sp_audio_smoothing.setValue(self._cfg.audio_smoothing_ms)
        self.sp_audio_smoothing.setToolTip("Attack is faster than release; larger values smooth meter movement more.")
        form.addRow("Audio smoothing:", self.sp_audio_smoothing)

        self.sp_ram_headroom = QDoubleSpinBox()
        self.sp_ram_headroom.setRange(1.0, 6.0)
        self.sp_ram_headroom.setSingleStep(0.5)
        self.sp_ram_headroom.setValue(float(self._cfg.ram_headroom_gb))
        form.addRow("RAM headroom target (GB):", self.sp_ram_headroom)
        self.cb_resource_mode = QComboBox()
        for label, value in (("Adaptive (recommended)", "adaptive"), ("Native (LM Studio decides)", "native"), ("Strict (conservative gate)", "strict")):
            self.cb_resource_mode.addItem(label, value)
        mode_index = self.cb_resource_mode.findData(self._cfg.resource_management_mode)
        self.cb_resource_mode.setCurrentIndex(max(0, mode_index))
        form.addRow("Resource management:", self.cb_resource_mode)

        self.sp_max_tok = QSpinBox()
        self.sp_max_tok.setRange(64, 8192)
        self.sp_max_tok.setSingleStep(128)
        self.sp_max_tok.setValue(self._cfg.max_response_tokens)
        form.addRow("Max Response Tokens:", self.sp_max_tok)

        self.sp_temp = QDoubleSpinBox()
        self.sp_temp.setRange(0.0, 2.0)
        self.sp_temp.setSingleStep(0.05)
        self.sp_temp.setValue(self._cfg.temperature)
        form.addRow("Temperature:", self.sp_temp)

        self.ed_system = QPlainTextEdit(self._cfg.system_prompt)
        self.ed_system.setMinimumHeight(140)
        form.addRow("Shared System Prompt:", self.ed_system)

        note = QLabel(
            "All models share the same SQLite conversation history and system prompt, "
            "automatically trimmed to fit inside the configured context window."
        )
        note.setWordWrap(True)
        note.setObjectName("Muted")
        form.addRow("", note)
        return w

    def _build_memory_tab(self) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)
        form.setContentsMargins(16, 16, 16, 16)
        form.setSpacing(10)

        self.chk_mem = QCheckBox("Enable persistent semantic memory retrieval")
        self.chk_mem.setChecked(self._cfg.memory_enabled)
        form.addRow("", self.chk_mem)

        self.chk_mem_auto = QCheckBox("Automatically index completed Q&A exchanges")
        self.chk_mem_auto.setChecked(self._cfg.memory_auto_index)
        form.addRow("", self.chk_mem_auto)
        self.chk_mem_selective = QCheckBox("Only auto-index explicit remember/preference/project requests")
        self.chk_mem_selective.setChecked(self._cfg.memory_selective_index)
        form.addRow("", self.chk_mem_selective)
        self.chk_summary = QCheckBox("Automatically summarize older conversation context near context limit")
        self.chk_summary.setChecked(self._cfg.conversation_auto_summarize)
        form.addRow("", self.chk_summary)

        self.cb_emb_role = QComboBox()
        self.cb_emb_role.addItem("EmbeddingGemma 300M (Primary)", "embedding_primary")
        self.cb_emb_role.addItem("Nomic Embed Text v1.5 (Alternative)", "embedding_alt")
        eidx = self.cb_emb_role.findData(self._cfg.memory_embedding_role)
        if eidx >= 0:
            self.cb_emb_role.setCurrentIndex(eidx)
        form.addRow("Active Embedding Model:", self.cb_emb_role)

        self.sp_mem_k = QSpinBox()
        self.sp_mem_k.setRange(1, 10)
        self.sp_mem_k.setValue(self._cfg.memory_top_k)
        form.addRow("Top-K Memories Injected:", self.sp_mem_k)

        self.sp_mem_min = QDoubleSpinBox()
        self.sp_mem_min.setRange(0.0, 1.0)
        self.sp_mem_min.setSingleStep(0.05)
        self.sp_mem_min.setValue(self._cfg.memory_min_score)
        form.addRow("Min Cosine Similarity:", self.sp_mem_min)

        self.chk_unload_emb = QCheckBox("Unload embedding model after each query (saves ~330MB RAM)")
        self.chk_unload_emb.setChecked(self._cfg.unload_embedding_after_use)
        form.addRow("", self.chk_unload_emb)
        return w

    def _build_voice_safety_tab(self, voice_caps: VoiceCapabilities) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)
        form.setContentsMargins(16, 16, 16, 16)
        form.setSpacing(10)

        self.chk_tts = QCheckBox("Speak assistant replies aloud (Offline TTS)")
        self.chk_tts.setChecked(self._cfg.tts_enabled)
        form.addRow("", self.chk_tts)

        self.sp_tts_rate = QSpinBox()
        self.sp_tts_rate.setRange(-10, 10)
        self.sp_tts_rate.setValue(self._cfg.tts_rate)
        form.addRow("Voice Speed (-10 to 10):", self.sp_tts_rate)

        self.sp_tts_vol = QSpinBox()
        self.sp_tts_vol.setRange(0, 100)
        self.sp_tts_vol.setValue(self._cfg.tts_volume)
        form.addRow("Voice Volume (0–100):", self.sp_tts_vol)

        lbl_voice = QLabel(
            f"TTS Backend: {voice_caps.tts_backend}\n"
            f"STT Backend: {voice_caps.stt_backend}\n"
            f"{voice_caps.stt_note}"
        )
        lbl_voice.setWordWrap(True)
        lbl_voice.setObjectName("Muted")
        form.addRow("Voice Status:", lbl_voice)
        self.btn_tts_test = QPushButton("Test Windows SAPI")
        self.btn_tts_test.setEnabled(self._voice is not None)
        self.btn_tts_test.clicked.connect(self._test_tts)
        form.addRow("TTS diagnostics:", self.btn_tts_test)

        self.cb_voice_reasoning_model = QComboBox()
        voice_reasoning_models = [model for model in self._models if not model.is_embedding]
        for model in voice_reasoning_models:
            self.cb_voice_reasoning_model.addItem(model.short_label, model.id)
        preferred_id = self._cfg.manual_model_id if not self._cfg.auto_route else ""
        model_index = self.cb_voice_reasoning_model.findData(preferred_id)
        if model_index < 0:
            model_index = next((index for index, model in enumerate(voice_reasoning_models)
                                if not model.is_embedding and model.reasoning_options), 0)
        if self.cb_voice_reasoning_model.count():
            self.cb_voice_reasoning_model.setCurrentIndex(model_index)
        self.cb_voice_reasoning_model.currentIndexChanged.connect(self._populate_voice_reasoning_options)
        form.addRow("Voice reasoning model:", self.cb_voice_reasoning_model)
        self.cb_voice_reasoning = QComboBox()
        self.cb_voice_reasoning.setAccessibleName("Voice reasoning preference")
        self.cb_voice_reasoning.setToolTip("Independent voice interaction reasoning preference for the selected model")
        self.cb_voice_reasoning.currentIndexChanged.connect(self._on_voice_reasoning_changed)
        form.addRow("Voice reasoning:", self.cb_voice_reasoning)
        self._populate_voice_reasoning_options()

        self.chk_tools = QCheckBox("Enable approved safe function calling (FunctionGemma 270M)")
        self.chk_tools.setChecked(self._cfg.tools_enabled)
        form.addRow("", self.chk_tools)

        safety_note = QLabel(
            "Security Policy: Unrestricted shell execution is permanently disabled. "
            "Write operations, app launches, and memory persistence always ask for "
            "your explicit confirmation before executing. Project file operations are "
            "strictly sandboxed inside the ASTER AI folder."
        )
        safety_note.setWordWrap(True)
        self.safety_note = safety_note
        safety_note.setStyleSheet(f"color: {self._theme.warn_text}; background: {self._theme.warn_bg}; padding: 6px; border-radius: 4px; font-size: 11px;")
        form.addRow("Safety:", safety_note)
        return w

    def _populate_voice_reasoning_options(self, *_args) -> None:
        if not hasattr(self, "cb_voice_reasoning"):
            return
        model_id = self.cb_voice_reasoning_model.currentData()
        model = next((item for item in self._models if item.id == model_id), None)
        options = reasoning_options_for_model(model)
        combo = self.cb_voice_reasoning
        combo.blockSignals(True)
        combo.clear()
        combo.addItem("Auto", "auto")
        ordered = [option for option in ("off", "on", "low", "medium", "high") if option in options]
        for option in ordered:
            combo.addItem(option.title(), option)
        saved = self._pending_voice_reasoning_preferences.get(
            str(model_id or ""), "off" if "off" in options else "auto"
        )
        index = combo.findData(str(saved).lower())
        combo.setCurrentIndex(index if index >= 0 else 0)
        combo.setEnabled(bool(options))
        if options:
            default = f" LM Studio default: {model.reasoning_default}." if model and model.reasoning_default else ""
            combo.setToolTip(f"{model.short_label}: Auto or {', '.join(ordered)}.{default}")
        else:
            combo.setToolTip("This model does not advertise native reasoning options; voice uses its model default.")
        combo.blockSignals(False)

    def _on_voice_reasoning_changed(self, _index: int) -> None:
        model_id = self.cb_voice_reasoning_model.currentData()
        if model_id:
            self._pending_voice_reasoning_preferences[str(model_id)] = str(
                self.cb_voice_reasoning.currentData() or "auto"
            )

    def _build_voice_diagnostics_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(7)
        self._diag_full_voice_text = ""
        self._diag_operation_active = False
        self._diag_started_at = 0.0
        self._diag_latest_metrics: dict = {}
        self._diag_last_metrics_render = 0.0
        self._diag_worker: _VoiceTaskWorker | None = None
        self._pending_model_paths = dict(self._cfg.stt_model_paths)

        selectors = QFormLayout()
        self.cb_stt_model = QComboBox()
        self.cb_stt_model.addItem("Whisper Tiny (lower RAM)", "tiny")
        self.cb_stt_model.addItem("Whisper Base (higher accuracy, more RAM)", "base")
        index = self.cb_stt_model.findData(self._cfg.stt_model_size)
        self.cb_stt_model.setCurrentIndex(index if index >= 0 else 0)
        selectors.addRow("Offline STT model:", self.cb_stt_model)

        self.cb_mic_device = QComboBox()
        self.cb_mic_device.addItem("Windows default input device", "")
        if self._voice:
            for name, label in self._voice.list_input_devices():
                self.cb_mic_device.addItem(label, name)
        device_index = self.cb_mic_device.findData(self._cfg.stt_input_device)
        self.cb_mic_device.setCurrentIndex(device_index if device_index >= 0 else 0)
        selectors.addRow("Microphone:", self.cb_mic_device)
        self.chk_diag_vad = QCheckBox("Use voice activity detection (uncheck temporarily to diagnose dropped speech)")
        self.chk_diag_vad.setChecked(self._cfg.stt_vad_enabled)
        selectors.addRow("VAD:", self.chk_diag_vad)
        layout.addLayout(selectors)

        self.lbl_diag_device = QLabel("Selected microphone: not probed")
        self.lbl_diag_device.setObjectName("Muted")
        self.lbl_diag_device.setWordWrap(True)
        layout.addWidget(self.lbl_diag_device)
        self.cb_mic_device.currentIndexChanged.connect(self._refresh_diag_device)

        meter_row = QHBoxLayout()
        meter_row.addWidget(QLabel("Live amplitude:"))
        self.bar_mic_level = QProgressBar()
        self.bar_mic_level.setRange(0, 100)
        self.bar_mic_level.setTextVisible(False)
        self.bar_mic_level.setFixedHeight(9)
        meter_row.addWidget(self.bar_mic_level, 1)
        self.lbl_mic_level = QLabel("0%")
        meter_row.addWidget(self.lbl_mic_level)
        layout.addLayout(meter_row)

        self.lbl_diag_stage = QLabel("Ready")
        self.lbl_diag_stage.setObjectName("SectionTitle")
        layout.addWidget(self.lbl_diag_stage)
        self.txt_voice_diagnostics = QPlainTextEdit()
        self.txt_voice_diagnostics.setReadOnly(True)
        self.txt_voice_diagnostics.setPlaceholderText("Recording metrics, model validation/loading, transcription duration, raw text and full errors appear here.")
        self.txt_voice_diagnostics.setMinimumHeight(115)
        layout.addWidget(self.txt_voice_diagnostics, 1)

        row1 = QHBoxLayout()
        self.btn_mic_test = QPushButton("Test Microphone")
        self.btn_mic_playback = QPushButton("Play Temporary Sample")
        self.btn_model_load = QPushButton("Validate & Load Whisper")
        for button in (self.btn_mic_test, self.btn_mic_playback, self.btn_model_load):
            row1.addWidget(button)
        layout.addLayout(row1)

        row2 = QHBoxLayout()
        self.btn_wav_transcribe = QPushButton("Transcribe WAV")
        self.btn_mic_transcribe = QPushButton("Transcribe Mic (No LLM)")
        self.btn_full_voice = QPushButton("Voice-to-Response Test")
        for button in (self.btn_wav_transcribe, self.btn_mic_transcribe, self.btn_full_voice):
            row2.addWidget(button)
        layout.addLayout(row2)

        row3 = QHBoxLayout()
        self.btn_model_download = QPushButton("Download Whisper Model")
        self.btn_model_cache = QPushButton("Check Model Cache")
        self.btn_model_import = QPushButton("Import Model Folder")
        self.btn_diag_cancel = QPushButton("Cancel Operation")
        self.btn_diag_cancel.setEnabled(False)
        for button in (self.btn_model_download, self.btn_model_cache, self.btn_model_import, self.btn_diag_cancel):
            row3.addWidget(button)
        layout.addLayout(row3)

        self._diag_events = VoiceSignalBridge(self)
        self._diag_events.stt_stage.connect(self._set_diag_stage)
        self._diag_events.stt_metrics.connect(self._update_voice_metrics)
        self._diag_events.stt_level.connect(self._set_diag_level)
        self._diag_events.stt_result.connect(self._on_diag_transcript)
        self._diag_events.stt_error.connect(self._on_diag_error)
        self._diag_events.stt_terminal.connect(self._on_diag_terminal)
        self.btn_mic_test.clicked.connect(self._test_microphone)
        self.btn_mic_playback.clicked.connect(self._play_temporary_sample)
        self.btn_model_load.clicked.connect(self._validate_and_load_model)
        self.btn_wav_transcribe.clicked.connect(self._transcribe_wav)
        self.btn_mic_transcribe.clicked.connect(lambda: self._start_mic_transcription(False))
        self.btn_full_voice.clicked.connect(lambda: self._start_mic_transcription(True))
        self.btn_model_download.clicked.connect(self._download_model)
        self.btn_model_cache.clicked.connect(self._check_model_cache)
        self.btn_model_import.clicked.connect(self._import_model_folder)
        self.btn_diag_cancel.clicked.connect(self._cancel_diag_operation)
        if not self._voice:
            for button in (self.btn_mic_test, self.btn_mic_playback, self.btn_model_load,
                           self.btn_wav_transcribe, self.btn_mic_transcribe, self.btn_full_voice,
                           self.btn_model_download, self.btn_model_cache, self.btn_model_import):
                button.setEnabled(False)
        else:
            self._refresh_diag_device()
        self._diag_watchdog = QTimer(self)
        self._diag_watchdog.setInterval(1000)
        self._diag_watchdog.timeout.connect(self._check_diag_timeout)
        return w

    @property
    def pending_full_voice_text(self) -> str:
        return self._diag_full_voice_text

    def _on_save(self) -> None:
        self._cfg.lm_studio_url = self.ed_url.text().strip()
        self._cfg.theme = str(self.cb_appearance_theme.currentData() or "jarvis")
        self._cfg.custom_accent_color = valid_custom_accent(self.ed_custom_accent.text())
        self._cfg.core_glow_intensity = self.sp_core_glow.value()
        self._cfg.interface_corner_radius = self.sp_corner_radius.value()
        self._cfg.single_llm_mode = self.chk_single_llm.isChecked()
        self._cfg.auto_load_models = self.chk_auto_load.isChecked()
        self._cfg.auto_route = self.chk_auto_route.isChecked()
        self._cfg.manual_model_id = self.cb_manual_model.currentData() or ""
        self._cfg.role_overrides = {
            role: cb.currentData() or ""
            for role, cb in self.role_combos.items()
            if cb.currentData()
        }
        self._cfg.context_length = self.sp_ctx.value()
        self._cfg.performance_profile = str(self.cb_performance.currentData() or "balanced")
        self._cfg.animation_fps = int(self.cb_anim_fps.currentData())
        self._cfg.particle_count = self.sp_particles.value(); self._cfg.particle_size = self.sp_particle_size.value()
        self._cfg.particle_glow = self.chk_particle_glow.isChecked(); self._cfg.particle_rotation_speed = self.sp_particle_speed.value()
        self._cfg.animation_transition_ms = self.sp_transition.value()
        self._cfg.animation_reduced_motion = self.chk_reduced_motion.isChecked()
        self._cfg.audio_reactivity_enabled = self.chk_audio_reactivity.isChecked()
        self._cfg.microphone_sensitivity = self.sp_mic_sensitivity.value()
        self._cfg.audio_animation_intensity = self.sp_audio_intensity.value()
        self._cfg.audio_smoothing_ms = self.sp_audio_smoothing.value()
        self._cfg.ram_headroom_gb = self.sp_ram_headroom.value()
        self._cfg.resource_management_mode = str(self.cb_resource_mode.currentData() or "adaptive")
        self._cfg.thermal_warning_c = self.sp_thermal_warning.value()
        self._cfg.max_response_tokens = self.sp_max_tok.value()
        self._cfg.temperature = self.sp_temp.value()
        self._cfg.system_prompt = self.ed_system.toPlainText().strip()
        self._cfg.memory_enabled = self.chk_mem.isChecked()
        self._cfg.memory_auto_index = self.chk_mem_auto.isChecked()
        self._cfg.memory_selective_index = self.chk_mem_selective.isChecked()
        self._cfg.conversation_auto_summarize = self.chk_summary.isChecked()
        self._cfg.memory_embedding_role = self.cb_emb_role.currentData()
        self._cfg.memory_top_k = self.sp_mem_k.value()
        self._cfg.memory_min_score = self.sp_mem_min.value()
        self._cfg.unload_embedding_after_use = self.chk_unload_emb.isChecked()
        self._cfg.tts_enabled = self.chk_tts.isChecked()
        self._cfg.tts_rate = self.sp_tts_rate.value()
        self._cfg.tts_volume = self.sp_tts_vol.value()
        self._cfg.stt_model_size = str(self.cb_stt_model.currentData())
        self._cfg.stt_input_device = str(self.cb_mic_device.currentData() or "")
        self._cfg.stt_vad_enabled = self.chk_diag_vad.isChecked()
        self._cfg.stt_model_paths = dict(self._pending_model_paths)
        self._cfg.reasoning_voice_preferences = dict(self._pending_voice_reasoning_preferences)
        selected_reasoning_model = self.cb_voice_reasoning_model.currentData()
        if selected_reasoning_model and self.cb_voice_reasoning.isEnabled():
            self._cfg.reasoning_voice_preferences[str(selected_reasoning_model)] = str(
                self.cb_voice_reasoning.currentData() or "auto"
            )
        self._cfg.tools_enabled = self.chk_tools.isChecked()
        self.accept()

    def _set_diag_stage(self, text: str) -> None:
        self.lbl_diag_stage.setText(text)

    def _set_diag_level(self, level: float) -> None:
        value = max(0, min(100, int(level * 100)))
        self.bar_mic_level.setValue(value)
        self.lbl_mic_level.setText(f"{value}%")

    def _update_voice_metrics(self, metrics: dict) -> None:
        self._diag_latest_metrics.update(metrics)
        if "transcription_seconds" in metrics:
            DIAGNOSTICS.update(whisper_ms=float(metrics["transcription_seconds"]) * 1000)
        if "load_seconds" in metrics:
            DIAGNOSTICS.update(whisper_load_ms=float(metrics["load_seconds"]) * 1000)
        now = time.monotonic()
        if now - self._diag_last_metrics_render < 0.1 and not any(
            key in metrics for key in ("transcription_seconds", "raw_text", "source_file")
        ):
            return
        self._diag_last_metrics_render = now
        fields = (
            "device_name", "device_id", "selected_device", "sample_rate", "channels",
            "sample_count", "duration_seconds", "input_sample_rate", "input_channels",
            "input_sample_count", "prepared_sample_rate", "prepared_sample_count",
            "model_path", "model_status", "load_seconds", "transcription_seconds",
            "segment_count", "language", "vad_filter", "raw_text", "source_file",
        )
        lines = [f"{key}: {self._diag_latest_metrics[key]}" for key in fields if key in self._diag_latest_metrics]
        if lines:
            self.txt_voice_diagnostics.setPlainText("\n".join(lines))

    def _refresh_diag_device(self) -> None:
        if not self._voice:
            return
        try:
            details = self._voice.input_device_details(self.cb_mic_device.currentData() or None)
            self.lbl_diag_device.setText(
                f"Selected microphone: {details['device_name']} | Device ID {details['device_id']} | "
                f"default {details['sample_rate']} Hz | {details['channels']} channel"
            )
        except Exception as exc:
            self.lbl_diag_device.setText(f"Microphone selection error: {type(exc).__name__}: {exc}")

    def _begin_diag_task(self, name: str) -> bool:
        if not self._voice:
            return False
        if self._diag_operation_active:
            self._set_diag_stage("A voice diagnostic is already running.")
            return False
        self._diag_operation_active = True
        self._diag_started_at = time.monotonic()
        self.btn_diag_cancel.setEnabled(True)
        self._set_diag_stage(name)
        self._diag_watchdog.start()
        return True

    def _run_voice_task(self, task: Callable[[Callable[[str], None], Callable[[dict], None], threading.Event], str], initial_stage: str) -> _VoiceTaskWorker | None:
        if not self._begin_diag_task(initial_stage):
            return None
        worker = _VoiceTaskWorker(task, self.parentWidget() or self)
        self._diag_worker = worker
        self._voice_workers.append(worker)
        worker.progress_text.connect(self._set_diag_stage)
        worker.metrics_data.connect(self._update_voice_metrics)
        worker.finished_text.connect(self._finish_voice_task)
        worker.finished.connect(self._voice_task_stopped)
        worker.start()
        return worker

    def _finish_voice_task(self, result: str) -> None:
        self.txt_voice_diagnostics.setPlainText(result)
        if "failed" in result.lower():
            self._set_diag_stage("Diagnostic failed")
        elif "cancelled" in result.lower():
            self._set_diag_stage("Cancelled after current operation returned")
        else:
            self._set_diag_stage("Diagnostic complete")

    def _voice_task_stopped(self) -> None:
        worker = self.sender()
        if worker in self._voice_workers:
            self._voice_workers.remove(worker)
        if worker is self._diag_worker:
            self._diag_worker = None
            self._diag_operation_active = False
            self._diag_watchdog.stop()
            self.btn_diag_cancel.setEnabled(False)

    def _check_diag_timeout(self) -> None:
        if not self._diag_operation_active:
            self._diag_watchdog.stop()
            return
        elapsed = time.monotonic() - self._diag_started_at
        if elapsed >= 120:
            self._set_diag_stage(
                f"Still running ({elapsed:.0f}s). If native Whisper is loading/transcribing, it cannot be safely killed; cancel is pending until that native call returns."
            )

    def _cancel_diag_operation(self) -> None:
        if self._diag_worker and self._diag_worker.isRunning():
            self._diag_worker.cancel_event.set()
            self._set_diag_stage("Cancellation requested; waiting for current operation to return...")
        elif self._diag_operation_active and self._voice:
            self._voice.cancel_voice_operation()
            self._set_diag_stage("Cancellation requested; waiting for current native operation to return...")

    def _test_microphone(self) -> None:
        if not self._voice:
            return
        name = self.cb_mic_device.currentData() or None
        self._run_voice_task(
            lambda stage, metrics, cancel: self._voice.test_microphone(
                name, on_level=self._diag_events.stt_level.emit,
                on_metrics=self._diag_events.stt_metrics.emit, cancel_event=cancel,
            ), "Recording microphone test sample"
        )

    def _play_temporary_sample(self) -> None:
        if not self._voice:
            return
        name = self.cb_mic_device.currentData() or None
        self._run_voice_task(
            lambda stage, metrics, cancel: self._voice.record_and_playback(
                name, on_level=self._diag_events.stt_level.emit,
                on_metrics=self._diag_events.stt_metrics.emit, cancel_event=cancel,
            ), "Recording temporary sample (kept in memory only)"
        )

    def _validate_and_load_model(self) -> None:
        if not self._voice:
            return
        size = str(self.cb_stt_model.currentData())
        path = self._pending_model_paths.get(size)
        self._run_voice_task(
            lambda stage, metrics, cancel: self._format_load_result(
                self._voice.validate_and_load_model(
                    size, custom_path=path, cancel_event=cancel,
                    on_stage=stage, on_metrics=metrics,
                )
            ), "Validating local CTranslate2 model"
        )

    @staticmethod
    def _format_load_result(result: dict) -> str:
        return (f"Model loaded successfully\nPath: {result['model_path']}\n"
                f"Status: {result['model_status']}\nLoad time: {result['load_seconds']:.2f}s\n"
                "Device: CPU INT8; local_files_only=True")

    def _transcribe_wav(self) -> None:
        if not self._voice:
            return
        file_path, _ = QFileDialog.getOpenFileName(self, "Select known-good PCM WAV", "", "WAV audio (*.wav)")
        if not file_path:
            return
        size, vad = str(self.cb_stt_model.currentData()), self.chk_diag_vad.isChecked()
        self._run_voice_task(
            lambda stage, metrics, cancel: self._format_transcription_result(
                self._voice.transcribe_wav_file(file_path, size, vad, stage, metrics, cancel)
            ), f"Transcribing WAV: {file_path}"
        )

    @staticmethod
    def _format_transcription_result(result: dict) -> str:
        metrics = result["metrics"]
        return (f"Raw recognized text: {result['text'] or '(empty)'}\n"
                f"Transcription: {metrics.get('transcription_seconds', 0):.2f}s | "
                f"Segments: {metrics.get('segment_count', 0)} | VAD: {metrics.get('vad_filter')}\n"
                f"Model: {metrics.get('model_path')} ({metrics.get('model_status')})")

    def _start_mic_transcription(self, full_response: bool) -> None:
        if not self._voice or not self._begin_diag_task("Recording microphone audio"):
            return
        self._diag_full_response = full_response
        self._voice.record_and_transcribe_async(
            model_size=str(self.cb_stt_model.currentData()),
            device_name=self.cb_mic_device.currentData() or None,
            vad_filter=self.chk_diag_vad.isChecked(),
            on_level=self._diag_events.stt_level.emit,
            on_result=self._diag_events.stt_result.emit,
            on_error=self._diag_events.stt_error.emit,
            on_stage=self._diag_events.stt_stage.emit,
            on_metrics=self._diag_events.stt_metrics.emit,
            on_terminal=self._diag_events.stt_terminal.emit,
        )

    def _on_diag_transcript(self, text: str) -> None:
        self.txt_voice_diagnostics.setPlainText(f"Raw recognized text: {text or '(empty)'}")
        if self._diag_full_response and text:
            self._diag_full_voice_text = text
            self.reject()  # main window starts LM Studio only after the modal diagnostics tab closes

    def _on_diag_error(self, message: str) -> None:
        self.txt_voice_diagnostics.setPlainText(f"Full voice error: {message}")

    def _on_diag_terminal(self, status: str, message: str) -> None:
        self._diag_operation_active = False
        self._diag_watchdog.stop()
        self.btn_diag_cancel.setEnabled(False)
        if status == "complete":
            self._set_diag_stage("Transcription complete")
        elif status == "empty":
            self._set_diag_stage("No speech recognized")
            self.txt_voice_diagnostics.appendPlainText(f"\n{message}")
        elif status == "cancelled":
            self._set_diag_stage("Cancelled after current native operation returned")
            self.txt_voice_diagnostics.appendPlainText(f"\n{message}")
        else:
            self._set_diag_stage("Voice diagnostic failed")
            self.txt_voice_diagnostics.appendPlainText(f"\n{message}")

    def _check_model_cache(self) -> None:
        if not self._voice:
            return
        size = str(self.cb_stt_model.currentData())
        path = self._voice.whisper_cache_path(size, self._pending_model_paths.get(size))
        self.txt_voice_diagnostics.setPlainText(
            f"Validated local model folder: {path}" if path else
            f"No valid local {size.title()} CTranslate2 model is configured. Download or import model.bin, config.json, and tokenizer.json."
        )

    def _download_model(self) -> None:
        if not self._voice:
            return
        size = str(self.cb_stt_model.currentData())

        def task(progress: Callable[[str], None], metrics: Callable[[dict], None], cancel: threading.Event) -> str:
            def report(done: int, total: int | None, file_name: str) -> None:
                if cancel.is_set():
                    raise VoiceOperationCancelled("Download cancelled by user.")
                progress(f"{file_name}: {done / total:.0%} ({done:,} / {total:,} bytes)" if total else file_name)
            path = self._voice.download_whisper_model(size, progress_cb=report)
            return f"Whisper {size.title()} downloaded and verified at {path}."

        worker = self._run_voice_task(task, f"Downloading Whisper {size.title()} (explicit request)")
        if worker:
            self.btn_model_download.setEnabled(False)
            worker.finished.connect(lambda: self.btn_model_download.setEnabled(True))

    def _import_model_folder(self) -> None:
        if not self._voice:
            return
        size = str(self.cb_stt_model.currentData())
        folder = QFileDialog.getExistingDirectory(self, f"Select Faster Whisper {size.title()} folder")
        if not folder:
            return
        try:
            path = self._voice.validate_model_folder(folder)
        except (OSError, ValueError) as exc:
            self.txt_voice_diagnostics.setPlainText(f"Model folder import failed: {type(exc).__name__}: {exc}")
            return
        self._pending_model_paths[size] = str(path)
        self.txt_voice_diagnostics.setPlainText(
            f"Imported folder registration validated:\n{path}\nSave Settings to persist this model path."
        )

    def _test_tts(self) -> None:
        if self._voice:
            self._run_voice_task(lambda stage, metrics, cancel: self._voice.verify_tts(), "Testing Windows SAPI")

    def _cancel_running_tasks(self) -> None:
        watchdog = getattr(self, "_diag_watchdog", None)
        if watchdog is not None:
            watchdog.stop()
        benchmark = getattr(self, "_benchmark_worker", None)
        if benchmark is not None and benchmark.isRunning():
            benchmark.cancel_event.set()
        running_voice = [worker for worker in getattr(self, "_voice_workers", []) if worker.isRunning()]
        for worker in running_voice:
            worker.cancel_event.set()
        if self._voice is not None and (running_voice or getattr(self, "_diag_operation_active", False)):
            self._voice.cancel_voice_operation()

    def done(self, result: int) -> None:
        # Cancel benchmark/voice work when the modal closes so no orphaned worker
        # keeps running after Cancel/Save or blocks main-window shutdown.
        self._cancel_running_tasks()
        super().done(result)

    def result_config(self) -> AppConfig:
        return self._cfg


class PermissionDialog(QDialog):
    """Explicit user approval prompt displayed before any modifying/system tool action."""

    def __init__(
        self,
        request: ToolCallRequest,
        theme: ThemePalette,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("ASTER AI — Action Approval Required")
        self.setModal(True)
        self.resize(480, 320)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(10)

        risk_color = (
            theme.danger
            if request.risk_level == "HIGH"
            else (theme.warn if request.risk_level == "MEDIUM" else theme.ok)
        )
        hdr = QLabel(f"PERMISSION REQUEST  ·  RISK: {request.risk_level}")
        hdr.setStyleSheet(
            f"color: {risk_color}; font-size: 12px; font-weight: 700; letter-spacing: 1.4px;"
        )
        layout.addWidget(hdr)

        desc = QLabel(f"<b>Tool:</b> {request.tool_name}<br><b>Action:</b> {request.description}")
        desc.setWordWrap(True)
        layout.addWidget(desc)

        if request.target_path:
            lbl_path = QLabel(f"<b>Target:</b> {request.target_path}")
            lbl_path.setWordWrap(True)
            lbl_path.setStyleSheet(f"color: {theme.accent_bright}; font-size: 11px;")
            layout.addWidget(lbl_path)

        args_view = QPlainTextEdit(json.dumps(request.arguments, indent=2, ensure_ascii=False))
        args_view.setReadOnly(True)
        args_view.setStyleSheet('font-family: "Consolas", monospace; font-size: 12px;')
        args_view.setMaximumHeight(130)
        layout.addWidget(args_view)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        btn_deny = QPushButton("Deny Action")
        btn_deny.setObjectName("DangerBtn")
        btn_deny.clicked.connect(self.reject)
        btn_ok = QPushButton("Approve & Execute")
        btn_ok.setObjectName("PrimaryBtn")
        btn_ok.clicked.connect(self.accept)
        btn_row.addWidget(btn_deny)
        btn_row.addWidget(btn_ok)
        layout.addLayout(btn_row)


class MemoryDialog(QDialog):
    """Inspect, search, add, delete, and re-index persistent local semantic memories."""

    def __init__(
        self,
        memory: SemanticMemory,
        embedding_model_id: str,
        on_status: Callable[[str], None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("ASTER AI — Semantic Memory Vault")
        self.resize(680, 460)
        self._memory = memory
        self._emb_model = embedding_model_id
        self._on_status = on_status
        self._index_worker = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)

        top = QHBoxLayout()
        self.lbl_model = QLabel(f"Active embedding model: <b>{embedding_model_id or 'None'}</b>")
        top.addWidget(self.lbl_model)
        top.addStretch()
        btn_reindex = QPushButton("Re-index All")
        btn_reindex.clicked.connect(self._reindex)
        top.addWidget(btn_reindex)
        self.btn_cancel_index = QPushButton("Cancel indexing")
        self.btn_cancel_index.clicked.connect(self._cancel_reindex)
        top.addWidget(self.btn_cancel_index)
        self.lbl_index_progress = QLabel("Indexing is idle")
        layout.addLayout(top)
        layout.addWidget(self.lbl_index_progress)

        add_row = QHBoxLayout()
        self.cb_memory_category = QComboBox()
        for label, key in (("Long-term fact", "long_term_fact"), ("User preference", "user_preference"), ("Project knowledge", "project_knowledge"), ("Conversation summary", "conversation_summary")):
            self.cb_memory_category.addItem(label, key)
        add_row.addWidget(self.cb_memory_category)
        self.ed_new = QLineEdit()
        self.ed_new.setPlaceholderText("Add a persistent fact (e.g., My GPU is AMD Radeon RX 6500M 4GB)...")
        btn_add = QPushButton("Remember")
        btn_add.setObjectName("PrimaryBtn")
        btn_add.clicked.connect(self._add_fact)
        add_row.addWidget(self.ed_new, 1)
        add_row.addWidget(btn_add)
        layout.addLayout(add_row)
        self.ed_search = QLineEdit(); self.ed_search.setPlaceholderText("Search memories…")
        self.ed_search.textChanged.connect(self._refresh); layout.addWidget(self.ed_search)

        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["ID", "Category", "Source", "Timestamp", "Relevance", "Memory Text"])
        self.table.horizontalHeader().setSectionResizeMode(5, QHeaderView.Stretch)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setColumnWidth(0, 48)
        self.table.setColumnWidth(1, 86)
        self.table.setColumnWidth(2, 165)
        layout.addWidget(self.table, 1)

        bottom = QHBoxLayout()
        btn_del = QPushButton("Delete Selected")
        btn_del.setObjectName("DangerBtn")
        btn_del.clicked.connect(self._delete_selected)
        bottom.addWidget(btn_del)
        btn_edit = QPushButton("Inspect / Edit Selected")
        btn_edit.clicked.connect(self._edit_selected)
        bottom.addWidget(btn_edit)
        bottom.addStretch()
        btn_close = QPushButton("Close")
        btn_close.clicked.connect(self.accept)
        bottom.addWidget(btn_close)
        layout.addLayout(bottom)

        self._refresh()

    def _refresh(self) -> None:
        items = self._memory.list_all()
        query = self.ed_search.text().lower() if hasattr(self, "ed_search") else ""
        items = [item for item in items if query in item.text.lower() or query in item.kind.lower()]
        self.table.setRowCount(len(items))
        for row_idx, item in enumerate(items):
            self.table.setItem(row_idx, 0, QTableWidgetItem(str(item.id)))
            self.table.setItem(row_idx, 1, QTableWidgetItem(item.category))
            self.table.setItem(row_idx, 2, QTableWidgetItem(item.source_conversation_id or "Manual"))
            self.table.setItem(row_idx, 3, QTableWidgetItem(item.created_at))
            self.table.setItem(row_idx, 4, QTableWidgetItem(str(item.score)))
            self.table.setItem(row_idx, 5, QTableWidgetItem(item.text))

    def _add_fact(self) -> None:
        text = self.ed_new.text().strip()
        if not text:
            return
        if not self._emb_model:
            QMessageBox.warning(self, "No Embedding Model", "Connect LM Studio with an embedding model first.")
            return
        try:
            sensitive = any(word in text.lower() for word in ("password", "secret", "api key", "ssn", "social security"))
            if sensitive and QMessageBox.question(self, "Sensitive memory", "This looks sensitive. Store it persistently anyway?") != QMessageBox.Yes:
                return
            self._memory.add_memory(text, self._emb_model, kind=str(self.cb_memory_category.currentData()), category=str(self.cb_memory_category.currentData()), sensitive=sensitive, status_cb=self._on_status)
            self.ed_new.clear()
            self._refresh()
        except Exception as exc:
            QMessageBox.critical(self, "Memory Error", str(exc))

    def _delete_selected(self) -> None:
        rows = {idx.row() for idx in self.table.selectedIndexes()}
        if not rows:
            return
        for r in rows:
            mid = int(self.table.item(r, 0).text())
            self._memory.storage.delete_memory(mid)
        self._refresh()

    def _edit_selected(self) -> None:
        rows = {idx.row() for idx in self.table.selectedIndexes()}
        if not rows: return
        row = next(iter(rows)); mid = int(self.table.item(row, 0).text())
        current = self._memory.storage.fetch_memory(mid)
        text, ok = QInputDialog.getMultiLineText(self, "Edit memory", "Memory text:", current["text"] if current else "")
        if ok and text.strip():
            try:
                self._memory.edit_memory(mid, text, self._emb_model, status_cb=self._on_status)
                self._refresh()
            except Exception as exc: QMessageBox.critical(self, "Memory Edit Failed", str(exc))

    def _reindex(self) -> None:
        if not self._emb_model:
            QMessageBox.warning(self, "No Embedding Model", "No embedding model is available.")
            return
        if self._index_worker and self._index_worker.isRunning(): return
        self._index_worker = _VoiceTaskWorker(
            lambda progress, _metrics, cancel: str(self._memory.reindex_all(
                self._emb_model, status_cb=progress, cancel_event=cancel, batch_size=8)), self)
        self._index_worker.progress_text.connect(self.lbl_index_progress.setText)
        self._index_worker.finished_text.connect(self._index_finished)
        self._index_worker.start()

    def _cancel_reindex(self) -> None:
        if self._index_worker and self._index_worker.isRunning():
            self._index_worker.cancel_event.set()
            self.lbl_index_progress.setText("Cancellation requested; current embedding batch will finish first.")

    def _index_finished(self, result: str) -> None:
        self.lbl_index_progress.setText(f"Indexing finished: {result}")
        if result.isdigit(): self._refresh()
