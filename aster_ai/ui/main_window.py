"""Main futuristic desktop command-center window for ASTER AI."""

from __future__ import annotations

import logging
import threading
import time
from typing import List, Optional

from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..config import AppConfig, estimate_tokens
from ..llm_client import LMStudioClient, LMStudioError, ModelInfo
from ..memory import MemoryHit, SemanticMemory
from ..monitor import HardwareMonitor
from ..router import ModelRouter, RouteDecision, resolve_role_map
from ..storage import Storage
from ..tools import ToolCallRequest, ToolRegistry
from ..voice import VoiceEngine
from .chat_widget import ChatTranscriptView, MessageBubble
from .core_widget import AICoreWidget
from .dialogs import MemoryDialog, PermissionDialog, SettingsDialog
from .telemetry_widget import TelemetryWidget
from .theme import build_stylesheet, get_theme

logger = logging.getLogger(__name__)


class _DiscoveryWorker(QThread):
    """Non-blocking background discovery of LM Studio models."""

    finished_discovery = Signal(list, str)  # (models, error_message)

    def __init__(self, client: LMStudioClient) -> None:
        super().__init__()
        self._client = client

    def run(self) -> None:
        try:
            models = self._client.discover_models()
            self.finished_discovery.emit(models, "")
        except Exception as exc:
            self.finished_discovery.emit([], str(exc))


class _InferenceWorker(QThread):
    """Handles routing, optional memory search, optional tool calling, single-LLM load, and streaming."""

    state_changed = Signal(str, str)  # (core_state, subtitle)
    models_updated = Signal(list)
    route_selected = Signal(object)  # RouteDecision
    context_info = Signal(int, int, list)  # (used_tokens, limit, memory_hits)
    tool_approval_needed = Signal(object)  # ToolCallRequest
    tool_result_ready = Signal(str, str)  # (tool_name, output)
    chunk_received = Signal(str)
    completed = Signal(str, int, str, str, str)  # (full_text, duration_ms, model_id, role_label, reason)
    failed = Signal(str)

    def __init__(
        self,
        config: AppConfig,
        client: LMStudioClient,
        router: ModelRouter,
        storage: Storage,
        memory: SemanticMemory,
        tools: ToolRegistry,
        conversation_id: str,
        user_prompt: str,
        discovered_models: List[ModelInfo],
        stop_event: threading.Event,
    ) -> None:
        super().__init__()
        self.config = config
        self.client = client
        self.router = router
        self.storage = storage
        self.memory = memory
        self.tools = tools
        self.conversation_id = conversation_id
        self.user_prompt = user_prompt
        self.discovered_models = list(discovered_models)
        self.stop_event = stop_event

        # Synchronization for explicit user permission dialog on main thread
        self._approval_event = threading.Event()
        self._approval_result = False

    def set_approval(self, approved: bool) -> None:
        self._approval_result = bool(approved)
        self._approval_event.set()

    def _status(self, msg: str) -> None:
        self.state_changed.emit("loading", msg)

    def run(self) -> None:
        start_total = time.perf_counter()
        try:
            # 1) Refresh installed models if empty
            if not self.discovered_models:
                self._status("Connecting to LM Studio...")
                self.discovered_models = self.client.discover_models()
                self.models_updated.emit(self.discovered_models)

            # 2) Route prompt to optimal model
            decision = self.router.route(self.user_prompt, self.discovered_models)
            if not decision:
                raise LMStudioError("No LLM models are installed in LM Studio.")
            self.route_selected.emit(decision)

            emb_model = self.router.resolve_embedding_model(self.discovered_models)
            emb_id = emb_model.id if emb_model else None

            # 3) Handle approved function calling when routed to function model
            tool_note = ""
            if decision.role == "function" and self.config.tools_enabled:
                self.state_changed.emit("thinking", f"Analyzing action with {decision.model_id}...")
                if self.config.auto_load_models:
                    self.client.ensure_single_llm_loaded(
                        decision.model_id,
                        single_llm_mode=False,  # FunctionGemma is only 291MB
                        context_length=min(self.config.context_length, 4096),
                        status_cb=self._status,
                    )
                req = self.tools.propose_tool_call(
                    self.client, decision.model_id, self.user_prompt
                )
                if req:
                    approved = True
                    if req.requires_approval:
                        self._approval_event.clear()
                        self.state_changed.emit("thinking", "Awaiting user approval...")
                        self.tool_approval_needed.emit(req)
                        self._approval_event.wait()
                        approved = self._approval_result

                    res = self.tools.execute(
                        req,
                        conversation_id=self.conversation_id,
                        approved=approved,
                        embedding_model_id=emb_id,
                        status_cb=self._status,
                    )
                    self.tool_result_ready.emit(req.tool_name, res.output)
                    tool_note = f"[Tool '{req.tool_name}' {'succeeded' if res.success else 'did not run'}]\n{res.output}"
                    # Summarize tool output naturally using primary model (or current model if manual)
                    if self.config.auto_route:
                        followup = self.router.route(
                            self.user_prompt,
                            self.discovered_models,
                            force_role="primary",
                        )
                        if followup:
                            decision = followup
                            decision.reason = f"Summarizing result of {req.tool_name}"
                            self.route_selected.emit(decision)

            # 4) Semantic memory retrieval (graceful on error so chat never breaks)
            memory_hits: List[MemoryHit] = []
            if self.config.memory_enabled and emb_id and self.storage.count_memories() > 0:
                try:
                    self.state_changed.emit("thinking", f"Searching memory ({emb_id.split('/')[-1]})...")
                    memory_hits = self.memory.search(
                        query=self.user_prompt,
                        embedding_model_id=emb_id,
                        top_k=self.config.memory_top_k,
                        min_score=self.config.memory_min_score,
                        unload_after=self.config.unload_embedding_after_use,
                    )
                except Exception as exc:
                    logger.debug("Semantic memory search skipped: %s", exc)

            # 5) Enforce single large LLM loaded at configured context length (default 4096)
            if self.config.auto_load_models:
                self.client.ensure_single_llm_loaded(
                    decision.model_id,
                    single_llm_mode=self.config.single_llm_mode,
                    context_length=self.config.context_length,
                    status_cb=self._status,
                )
                refreshed = self.client.discover_models()
                self.discovered_models = refreshed
                self.models_updated.emit(refreshed)

            # 6) Build shared token-budgeted context across models
            snippets = [f"[{h.kind} | {h.score:.2f}] {h.text}" for h in memory_hits]
            if tool_note:
                snippets.append(tool_note)
            messages, used_tokens = self.storage.build_shared_context(
                conversation_id=self.conversation_id,
                system_prompt=self.config.system_prompt,
                context_limit=self.config.context_length,
                response_reserve=min(self.config.max_response_tokens, self.config.context_length // 3),
                memory_snippets=snippets,
            )
            self.context_info.emit(used_tokens, self.config.context_length, memory_hits)

            # 7) Stream real inference tokens from LM Studio
            self.state_changed.emit("thinking", f"Waiting for {decision.model_id.split('/')[-1]}...")
            reasoning_shown = False

            def _on_reasoning(_r: str) -> None:
                nonlocal reasoning_shown
                if not reasoning_shown:
                    reasoning_shown = True
                    self.state_changed.emit(
                        "thinking", f"Reasoning ({decision.model_id.split('/')[-1]})..."
                    )

            gen = self.client.stream_chat(
                model_id=decision.model_id,
                messages=messages,
                temperature=self.config.temperature,
                max_tokens=self.config.max_response_tokens,
                stop_event=self.stop_event,
                on_reasoning=_on_reasoning,
            )
            chunks: List[str] = []
            try:
                for delta in gen:
                    if not chunks:
                        self.state_changed.emit(
                            "streaming", f"Streaming from {decision.model_id.split('/')[-1]}"
                        )
                    chunks.append(delta)
                    self.chunk_received.emit(delta)
            except StopIteration:
                pass

            full_text = "".join(chunks).strip()
            duration_ms = int((time.perf_counter() - start_total) * 1000)

            # 8) Optional auto-indexing of Q&A into local semantic memory
            if (
                self.config.memory_enabled
                and self.config.memory_auto_index
                and emb_id
                and full_text
                and not self.stop_event.is_set()
                and len(self.user_prompt) >= 12
            ):
                try:
                    entry = f"User: {self.user_prompt[:320]} | ASTER: {full_text[:480]}"
                    self.memory.add_memory(
                        text=entry,
                        embedding_model_id=emb_id,
                        kind="conversation",
                        source_conversation_id=self.conversation_id,
                        unload_after=self.config.unload_embedding_after_use,
                    )
                except Exception as exc:
                    logger.debug("Auto memory index skipped: %s", exc)

            self.completed.emit(
                full_text,
                duration_ms,
                decision.model_id,
                decision.role_label,
                decision.reason,
            )
        except Exception as exc:
            logger.exception("Inference worker failed")
            self.failed.emit(str(exc))


class ChatInputEdit(QPlainTextEdit):
    """Multi-line prompt box where Enter sends and Shift+Enter inserts a newline."""

    send_requested = Signal()

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() in (Qt.Key_Return, Qt.Key_Enter) and not (
            event.modifiers() & Qt.ShiftModifier
        ):
            self.send_requested.emit()
            return
        super().keyPressEvent(event)


class AsterMainWindow(QMainWindow):
    """Main futuristic ASTER AI desktop window."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("ASTER AI — Offline Desktop Assistant")
        self.resize(1340, 820)
        self.setMinimumSize(1020, 680)

        self.storage = Storage()
        self.config: AppConfig = self.storage.load_config()
        self.theme = get_theme(self.config.theme)

        self.client = LMStudioClient(
            base_url=self.config.lm_studio_url,
            context_length=self.config.context_length,
            load_timeout=self.config.load_timeout_seconds,
            request_timeout=self.config.request_timeout_seconds,
        )
        self.router = ModelRouter(self.config)
        self.monitor = HardwareMonitor()
        self.memory = SemanticMemory(self.storage, self.client)
        self.tools = ToolRegistry(self.storage, self.monitor, self.memory)
        self.voice = VoiceEngine()

        self._models: List[ModelInfo] = []
        self._current_conv_id: Optional[str] = None
        self._active_bubble: Optional[MessageBubble] = None
        self._worker: Optional[_InferenceWorker] = None
        self._discovery_worker: Optional[_DiscoveryWorker] = None
        self._stop_event = threading.Event()
        self._listening = False

        self._build_ui()
        self._apply_theme(self.config.theme)
        self._load_conversation_list()
        self._ensure_initial_conversation()

        # Start real hardware monitor & poll UI smoothly at 1 Hz
        self.monitor.start()
        self._telemetry_timer = QTimer(self)
        self._telemetry_timer.setInterval(1000)
        self._telemetry_timer.timeout.connect(self._refresh_telemetry)
        self._telemetry_timer.start()

        # Auto-discover LM Studio models on startup
        QTimer.singleShot(250, self.refresh_models)

        # Shortcuts
        QShortcut(QKeySequence("Ctrl+N"), self, self.new_conversation)
        QShortcut(QKeySequence("Ctrl+,"), self, self.open_settings)

    # ── UI Construction ──────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        main_v = QVBoxLayout(root)
        main_v.setContentsMargins(0, 0, 0, 0)
        main_v.setSpacing(0)

        main_v.addWidget(self._build_header_bar())

        body_h = QHBoxLayout()
        body_h.setContentsMargins(0, 0, 0, 0)
        body_h.setSpacing(0)
        body_h.addWidget(self._build_sidebar())
        body_h.addWidget(self._build_center_stage(), 1)
        body_h.addWidget(self._build_inspector())
        main_v.addLayout(body_h, 1)

    def _build_header_bar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("HeaderBar")
        bar.setFixedHeight(56)
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(16, 8, 16, 8)
        layout.setSpacing(10)

        self.lbl_logo = QLabel("ASTER AI")
        self.lbl_logo.setObjectName("LogoTitle")
        layout.addWidget(self.lbl_logo)

        self.lbl_conn = QLabel("● CONNECTING")
        self.lbl_conn.setObjectName("Badge")
        layout.addWidget(self.lbl_conn)

        self.lbl_active_model = QLabel("MODEL: DISCOVERING...")
        self.lbl_active_model.setObjectName("ActiveModelBadge")
        layout.addWidget(self.lbl_active_model)

        layout.addStretch()

        self.lbl_route_pill = QLabel("AUTO-ROUTE")
        self.lbl_route_pill.setObjectName("Badge")
        layout.addWidget(self.lbl_route_pill)

        btn_refresh = QPushButton("Refresh")
        btn_refresh.setObjectName("IconBtn")
        btn_refresh.setToolTip("Re-discover models from LM Studio API")
        btn_refresh.clicked.connect(self.refresh_models)
        layout.addWidget(btn_refresh)

        btn_memory = QPushButton("Memory")
        btn_memory.setObjectName("IconBtn")
        btn_memory.setToolTip("Open local semantic memory vault")
        btn_memory.clicked.connect(self.open_memory_dialog)
        layout.addWidget(btn_memory)

        self.btn_theme = QPushButton("ULTRON" if self.config.theme == "jarvis" else "JARVIS")
        self.btn_theme.setObjectName("ThemeBtn")
        self.btn_theme.setToolTip("Switch between JARVIS (Blue) and Ultron (Red) themes")
        self.btn_theme.clicked.connect(self.toggle_theme)
        layout.addWidget(self.btn_theme)

        btn_settings = QPushButton("Settings")
        btn_settings.setObjectName("IconBtn")
        btn_settings.clicked.connect(self.open_settings)
        layout.addWidget(btn_settings)

        return bar

    def _build_sidebar(self) -> QFrame:
        panel = QFrame()
        panel.setObjectName("SidePanel")
        panel.setFixedWidth(240)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        btn_new = QPushButton("+  New Session")
        btn_new.setObjectName("PrimaryBtn")
        btn_new.clicked.connect(self.new_conversation)
        layout.addWidget(btn_new)

        self.ed_search = QLineEdit()
        self.ed_search.setPlaceholderText("Search history...")
        self.ed_search.textChanged.connect(self._load_conversation_list)
        layout.addWidget(self.ed_search)

        hdr = QLabel("CONVERSATION HISTORY")
        hdr.setObjectName("SectionTitle")
        layout.addWidget(hdr)

        self.conv_list = QListWidget()
        self.conv_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.conv_list.setTextElideMode(Qt.ElideRight)
        self.conv_list.itemClicked.connect(self._on_conv_selected)
        layout.addWidget(self.conv_list, 1)

        actions = QHBoxLayout()
        btn_ren = QPushButton("Rename")
        btn_ren.clicked.connect(self._rename_current_conversation)
        btn_del = QPushButton("Delete")
        btn_del.clicked.connect(self._delete_current_conversation)
        actions.addWidget(btn_ren)
        actions.addWidget(btn_del)
        layout.addLayout(actions)

        return panel

    def _build_center_stage(self) -> QWidget:
        center = QWidget()
        layout = QVBoxLayout(center)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.core_widget = AICoreWidget(self.theme)
        layout.addWidget(self.core_widget)

        self.chat_view = ChatTranscriptView(self.theme)
        layout.addWidget(self.chat_view, 1)

        dock_wrap = QWidget()
        dock_wrap_l = QVBoxLayout(dock_wrap)
        dock_wrap_l.setContentsMargins(16, 6, 16, 14)
        dock_wrap_l.setSpacing(6)

        # Quick model selector strip
        strip = QHBoxLayout()
        strip.setContentsMargins(2, 0, 2, 0)
        strip.setSpacing(8)
        lbl_sel = QLabel("ROUTING:")
        lbl_sel.setObjectName("SectionTitle")
        strip.addWidget(lbl_sel)

        self.cb_quick_model = QComboBox()
        self.cb_quick_model.setMinimumWidth(230)
        self.cb_quick_model.currentIndexChanged.connect(self._on_quick_model_changed)
        strip.addWidget(self.cb_quick_model)

        self.lbl_ctx_inline = QLabel(f"CTX 0 / {self.config.context_length}")
        self.lbl_ctx_inline.setObjectName("Muted")
        strip.addStretch()
        strip.addWidget(self.lbl_ctx_inline)
        dock_wrap_l.addLayout(strip)

        # Input dock
        dock = QFrame()
        dock.setObjectName("InputDock")
        dl = QHBoxLayout(dock)
        dl.setContentsMargins(10, 8, 10, 8)
        dl.setSpacing(8)

        self.btn_mic = QPushButton("Mic")
        self.btn_mic.setObjectName("IconBtn")
        self.btn_mic.setFixedHeight(38)
        self.btn_mic.setToolTip("Offline microphone voice input")
        self.btn_mic.clicked.connect(self._toggle_mic)
        dl.addWidget(self.btn_mic)

        self.input_box = ChatInputEdit()
        self.input_box.setObjectName("ChatInput")
        self.input_box.setPlaceholderText("Ask ASTER AI anything... (Enter to send, Shift+Enter for newline)")
        self.input_box.setFixedHeight(58)
        self.input_box.send_requested.connect(self.send_message)
        dl.addWidget(self.input_box, 1)

        self.btn_tts = QPushButton("Voice ON" if self.config.tts_enabled else "Voice OFF")
        self.btn_tts.setObjectName("IconBtn")
        self.btn_tts.setFixedHeight(38)
        self.btn_tts.setToolTip("Toggle offline spoken replies (Windows SAPI)")
        self.btn_tts.clicked.connect(self._toggle_tts)
        dl.addWidget(self.btn_tts)

        self.btn_send = QPushButton("SEND")
        self.btn_send.setObjectName("PrimaryBtn")
        self.btn_send.setFixedHeight(38)
        self.btn_send.clicked.connect(self._on_send_or_stop)
        dl.addWidget(self.btn_send)

        dock_wrap_l.addWidget(dock)
        layout.addWidget(dock_wrap)
        return center

    def _build_inspector(self) -> QFrame:
        panel = QFrame()
        panel.setObjectName("InspectorPanel")
        panel.setFixedWidth(285)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        self.telemetry = TelemetryWidget(self.theme)
        layout.addWidget(self.telemetry)

        # Model Matrix Card
        matrix = QFrame()
        matrix.setObjectName("Card")
        ml = QVBoxLayout(matrix)
        ml.setContentsMargins(12, 10, 12, 10)
        ml.setSpacing(5)
        mh = QLabel("MODEL ROUTER")
        mh.setObjectName("SectionTitle")
        ml.addWidget(mh)
        self.lbl_models_summary = QLabel("Waiting for LM Studio discovery...")
        self.lbl_models_summary.setWordWrap(True)
        self.lbl_models_summary.setStyleSheet('font-family: "Consolas", monospace; font-size: 10.5px;')
        ml.addWidget(self.lbl_models_summary)
        layout.addWidget(matrix)

        # Context & Memory Card
        ctx_card = QFrame()
        ctx_card.setObjectName("Card")
        cl = QVBoxLayout(ctx_card)
        cl.setContentsMargins(12, 10, 12, 10)
        cl.setSpacing(5)
        ch = QLabel("CONTEXT & MEMORY")
        ch.setObjectName("SectionTitle")
        cl.addWidget(ch)
        self.ctx_bar = QProgressBar()
        self.ctx_bar.setRange(0, self.config.context_length)
        self.ctx_bar.setValue(0)
        self.ctx_bar.setTextVisible(False)
        self.ctx_bar.setFixedHeight(7)
        cl.addWidget(self.ctx_bar)
        self.lbl_mem_status = QLabel("Semantic memories: 0")
        self.lbl_mem_status.setObjectName("Muted")
        self.lbl_mem_status.setWordWrap(True)
        cl.addWidget(self.lbl_mem_status)
        layout.addWidget(ctx_card)

        # Routing & Safety Audit Log Card
        log_card = QFrame()
        log_card.setObjectName("Card")
        ll = QVBoxLayout(log_card)
        ll.setContentsMargins(12, 10, 12, 10)
        ll.setSpacing(5)
        lh = QLabel("ACTIVITY LOG")
        lh.setObjectName("SectionTitle")
        ll.addWidget(lh)
        self.lbl_activity = QLabel("Offline mode active.\nNo unrestricted shell access.")
        self.lbl_activity.setObjectName("Muted")
        self.lbl_activity.setWordWrap(True)
        self.lbl_activity.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        ll.addWidget(self.lbl_activity, 1)
        layout.addWidget(log_card, 1)

        return panel

    # ── Theme ────────────────────────────────────────────────────────────────

    def _apply_theme(self, theme_name: str) -> None:
        self.theme = get_theme(theme_name)
        self.config.theme = self.theme.key
        self.setStyleSheet(build_stylesheet(self.theme))
        self.core_widget.set_theme(self.theme)
        self.telemetry.set_theme(self.theme)
        self.chat_view.set_theme(self.theme)
        self.btn_theme.setText("ULTRON" if self.theme.key == "jarvis" else "JARVIS")
        self._refresh_telemetry()

    def toggle_theme(self) -> None:
        nxt = "ultron" if self.theme.key == "jarvis" else "jarvis"
        self._apply_theme(nxt)
        self.storage.save_config(self.config)
        self._log_activity(f"Theme switched to {nxt.upper()}.")

    # ── Discovery & Telemetry ────────────────────────────────────────────────

    def refresh_models(self) -> None:
        if self._discovery_worker and self._discovery_worker.isRunning():
            return
        self.lbl_conn.setText("● PROBING")
        self._discovery_worker = _DiscoveryWorker(self.client)
        self._discovery_worker.finished_discovery.connect(self._on_models_discovered)
        self._discovery_worker.start()

    def _on_models_discovered(self, models: list, error: str) -> None:
        if error:
            self.lbl_conn.setText("● OFFLINE")
            self.lbl_conn.setStyleSheet(f"color: {self.theme.danger};")
            self.lbl_active_model.setText("MODEL: LM STUDIO UNREACHABLE")
            self.lbl_models_summary.setText(error)
            self.core_widget.set_state("error", "Start LM Studio on port 1235")
            self._log_activity(f"Discovery failed: {error}")
            return

        self._models = list(models)
        self.lbl_conn.setText(f"● ONLINE ({len(self._models)})")
        self.lbl_conn.setStyleSheet(f"color: {self.theme.ok};")
        self._update_model_displays()
        if not (self._worker and self._worker.isRunning()):
            self.core_widget.set_state("idle", "Local neural models ready")
        self._log_activity(f"Discovered {len(self._models)} models via LM Studio API.")

    def _update_model_displays(self) -> None:
        # Populate quick selector without firing indexChanged loop
        self.cb_quick_model.blockSignals(True)
        self.cb_quick_model.clear()
        self.cb_quick_model.addItem("Auto-Route (Smart Selection)", "__AUTO__")
        for m in self._models:
            if not m.is_embedding:
                loaded_tag = " [LOADED]" if m.loaded else ""
                self.cb_quick_model.addItem(f"{m.id}{loaded_tag}", m.id)

        if self.config.auto_route:
            self.cb_quick_model.setCurrentIndex(0)
        else:
            idx = self.cb_quick_model.findData(self.config.manual_model_id)
            self.cb_quick_model.setCurrentIndex(idx if idx >= 0 else 0)
        self.cb_quick_model.blockSignals(False)

        # Active loaded LLM indicator
        loaded_llms = [m for m in self._models if m.loaded and m.is_large_llm]
        if loaded_llms:
            m = loaded_llms[0]
            ctx_info = f" · {m.loaded_context_length}" if m.loaded_context_length else ""
            self.lbl_active_model.setText(f"ACTIVE: {m.id.split('/')[-1]}{ctx_info}")
        else:
            primary = resolve_role_map(self._models, self.config.role_overrides).get("primary")
            hint = primary.id.split("/")[-1] if primary else "None loaded"
            self.lbl_active_model.setText(f"STANDBY: {hint}")

        self.lbl_route_pill.setText("AUTO-ROUTE" if self.config.auto_route else "MANUAL LOCK")

        # Role matrix readout
        rmap = resolve_role_map(self._models, self.config.role_overrides)
        lines = []
        short_names = {
            "primary": "PRI",
            "reasoning": "RZN",
            "coding": "COD",
            "function": "FNC",
            "embedding_primary": "EM1",
            "embedding_alt": "EM2",
        }
        for role, m in rmap.items():
            tag = short_names.get(role, role[:3].upper())
            if m:
                dot = "●" if m.loaded else "○"
                lines.append(f"{dot} {tag}: {m.id.split('/')[-1]}")
            else:
                lines.append(f"× {tag}: missing")
        self.lbl_models_summary.setText("\n".join(lines))
        self.lbl_mem_status.setText(
            f"Semantic memories: {self.storage.count_memories()} "
            f"({'ON' if self.config.memory_enabled else 'OFF'})"
        )

    def _on_quick_model_changed(self) -> None:
        data = self.cb_quick_model.currentData()
        if data == "__AUTO__":
            self.config.auto_route = True
        elif data:
            self.config.auto_route = False
            self.config.manual_model_id = str(data)
        self.router.update_config(self.config)
        self.storage.save_config(self.config)
        self.lbl_route_pill.setText("AUTO-ROUTE" if self.config.auto_route else "MANUAL LOCK")

    def _refresh_telemetry(self) -> None:
        self.telemetry.update_stats(self.monitor.snapshot())

    # ── Conversations ────────────────────────────────────────────────────────

    def _ensure_initial_conversation(self) -> None:
        convs = self.storage.list_conversations()
        if convs:
            self._open_conversation(convs[0].id)
        else:
            self.new_conversation()

    def _load_conversation_list(self) -> None:
        query = self.ed_search.text().strip() if hasattr(self, "ed_search") else ""
        convs = self.storage.list_conversations(search=query)
        self.conv_list.blockSignals(True)
        self.conv_list.clear()
        for c in convs:
            item = QListWidgetItem(f"{c.title}  ({c.message_count})")
            item.setData(Qt.UserRole, c.id)
            self.conv_list.addItem(item)
            if c.id == self._current_conv_id:
                self.conv_list.setCurrentItem(item)
        self.conv_list.blockSignals(False)

    def new_conversation(self) -> None:
        conv = self.storage.create_conversation("New Session")
        self._current_conv_id = conv.id
        self.chat_view.clear_messages()
        self.ctx_bar.setValue(0)
        self.lbl_ctx_inline.setText(f"CTX 0 / {self.config.context_length}")
        self._load_conversation_list()
        self.input_box.setFocus()

    def _on_conv_selected(self, item: QListWidgetItem) -> None:
        cid = item.data(Qt.UserRole)
        if cid and cid != self._current_conv_id:
            self._open_conversation(cid)

    def _open_conversation(self, conv_id: str) -> None:
        self._current_conv_id = conv_id
        self.chat_view.clear_messages()
        msgs = self.storage.get_messages(conv_id)
        total_tok = estimate_tokens(self.config.system_prompt)
        for m in msgs:
            self.chat_view.add_message(
                role=m.role,
                content=m.content,
                model_id=m.model_id,
                routing_label=m.routing_role,
                routing_reason=m.routing_reason,
                duration_ms=m.duration_ms,
            )
            total_tok += m.approx_tokens
        self.ctx_bar.setMaximum(self.config.context_length)
        self.ctx_bar.setValue(min(total_tok, self.config.context_length))
        self.lbl_ctx_inline.setText(f"CTX ~{total_tok} / {self.config.context_length}")
        self._load_conversation_list()

    def _rename_current_conversation(self) -> None:
        if not self._current_conv_id:
            return
        conv = self.storage.get_conversation(self._current_conv_id)
        if not conv:
            return
        new_title, ok = QInputDialog.getText(self, "Rename Session", "Title:", text=conv.title)
        if ok and new_title.strip():
            self.storage.rename_conversation(self._current_conv_id, new_title)
            self._load_conversation_list()

    def _delete_current_conversation(self) -> None:
        if not self._current_conv_id:
            return
        reply = QMessageBox.question(
            self,
            "Delete Session",
            "Delete this conversation from local SQLite storage?",
            QMessageBox.Yes | QMessageBox.No,
        )
        if reply == QMessageBox.Yes:
            self.storage.delete_conversation(self._current_conv_id)
            self._current_conv_id = None
            self._ensure_initial_conversation()
            self._load_conversation_list()

    # ── Messaging & Inference ────────────────────────────────────────────────

    def _on_send_or_stop(self) -> None:
        if self._worker and self._worker.isRunning():
            self._stop_event.set()
            self.btn_send.setEnabled(False)
            self._log_activity("Stopping active generation...")
            return
        self.send_message()

    def send_message(self) -> None:
        if self._worker and self._worker.isRunning():
            return
        prompt = self.input_box.toPlainText().strip()
        if not prompt:
            return
        if not self._current_conv_id:
            self.new_conversation()
        assert self._current_conv_id is not None

        self.input_box.clear()
        self.voice.stop_speaking()

        # Auto-title new session from first prompt
        conv = self.storage.get_conversation(self._current_conv_id)
        if conv and conv.title == "New Session" and conv.message_count == 0:
            auto_title = prompt[:38].strip() + ("…" if len(prompt) > 38 else "")
            self.storage.rename_conversation(self._current_conv_id, auto_title)

        self.storage.add_message(self._current_conv_id, "user", prompt)
        self.chat_view.add_message("user", prompt)
        self._load_conversation_list()

        self._active_bubble = self.chat_view.add_message("assistant", "")
        self._stop_event.clear()
        self.btn_send.setText("STOP")
        self.btn_send.setObjectName("DangerBtn")
        self.btn_send.setStyle(self.btn_send.style())
        self.core_widget.set_state("thinking", "Routing prompt...")

        self._worker = _InferenceWorker(
            config=self.config,
            client=self.client,
            router=self.router,
            storage=self.storage,
            memory=self.memory,
            tools=self.tools,
            conversation_id=self._current_conv_id,
            user_prompt=prompt,
            discovered_models=self._models,
            stop_event=self._stop_event,
        )
        self._worker.state_changed.connect(self.core_widget.set_state)
        self._worker.models_updated.connect(self._on_models_updated_live)
        self._worker.route_selected.connect(self._on_route_selected)
        self._worker.context_info.connect(self._on_context_info)
        self._worker.tool_approval_needed.connect(self._on_tool_approval_needed)
        self._worker.tool_result_ready.connect(self._on_tool_result_ready)
        self._worker.chunk_received.connect(self._on_chunk)
        self._worker.completed.connect(self._on_completed)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _on_models_updated_live(self, models: list) -> None:
        self._models = list(models)
        self._update_model_displays()

    def _on_route_selected(self, decision: RouteDecision) -> None:
        self.lbl_active_model.setText(f"ACTIVE: {decision.model_id.split('/')[-1]}")
        self._log_activity(f"Routed → {decision.model_id}\nReason: {decision.reason}")

    def _on_context_info(self, used: int, limit: int, hits: list) -> None:
        self.ctx_bar.setMaximum(max(1, limit))
        self.ctx_bar.setValue(min(used, limit))
        self.lbl_ctx_inline.setText(f"CTX {used} / {limit}")
        mem_count = self.storage.count_memories()
        if hits:
            best = ", ".join(f"{h.score:.2f}" for h in hits[:3])
            self.lbl_mem_status.setText(
                f"Semantic memories: {mem_count}\nRetrieved {len(hits)} hit(s) [{best}]"
            )
        else:
            self.lbl_mem_status.setText(f"Semantic memories: {mem_count}")

    def _on_tool_approval_needed(self, req: ToolCallRequest) -> None:
        dlg = PermissionDialog(req, self.theme, self)
        dlg.setStyleSheet(build_stylesheet(self.theme))
        approved = dlg.exec() == PermissionDialog.Accepted
        if self._worker:
            self._worker.set_approval(approved)

    def _on_tool_result_ready(self, tool_name: str, output: str) -> None:
        self.chat_view.add_message("tool", output, model_id=tool_name, routing_label="Tool Output")
        if self._current_conv_id:
            self.storage.add_message(
                self._current_conv_id,
                "tool",
                f"[{tool_name}] {output}",
                model_id=tool_name,
                routing_role="Tool Output",
            )
        # Re-insert a fresh empty assistant bubble right after tool result for the summary
        self._active_bubble = self.chat_view.add_message("assistant", "")
        self._log_activity(f"Tool '{tool_name}' executed.")

    def _on_chunk(self, delta: str) -> None:
        if self._active_bubble:
            self._active_bubble.append_text(delta)
            self.chat_view.scroll_to_bottom()
        self.core_widget.pulse(0.75)

    def _reset_send_button(self) -> None:
        self.btn_send.setEnabled(True)
        self.btn_send.setText("SEND")
        self.btn_send.setObjectName("PrimaryBtn")
        self.btn_send.setStyle(self.btn_send.style())

    def _on_completed(
        self,
        full_text: str,
        duration_ms: int,
        model_id: str,
        role_label: str,
        reason: str,
    ) -> None:
        self._reset_send_button()
        if self._active_bubble:
            if not full_text:
                self._active_bubble.set_text("_(No output returned — generation stopped or empty.)_")
            self._active_bubble.set_stats(duration_ms, model_id)
            self._active_bubble = None

        if self._current_conv_id and full_text:
            self.storage.add_message(
                self._current_conv_id,
                "assistant",
                full_text,
                model_id=model_id,
                routing_role=role_label,
                routing_reason=reason,
                duration_ms=duration_ms,
            )
            self._load_conversation_list()

        self.lbl_mem_status.setText(
            f"Semantic memories: {self.storage.count_memories()} "
            f"({'ON' if self.config.memory_enabled else 'OFF'})"
        )
        self.core_widget.set_state("idle", f"Completed in {duration_ms / 1000.0:.2f}s")

        if self.config.tts_enabled and full_text:
            self.voice.speak_async(
                full_text,
                rate=self.config.tts_rate,
                volume=self.config.tts_volume,
                on_start=lambda: self.core_widget.set_state("speaking", "Speaking response..."),
                on_done=lambda: self.core_widget.set_state("idle", "Ready"),
            )

    def _on_failed(self, err: str) -> None:
        self._reset_send_button()
        if self._active_bubble:
            self._active_bubble.set_text(f"**Error:** {err}")
            self._active_bubble = None
        self.core_widget.set_state("error", "Local inference error")
        self._log_activity(f"ERROR: {err}")

    # ── Voice Controls ───────────────────────────────────────────────────────

    def _toggle_tts(self) -> None:
        self.config.tts_enabled = not self.config.tts_enabled
        self.storage.save_config(self.config)
        self.btn_tts.setText("Voice ON" if self.config.tts_enabled else "Voice OFF")
        if not self.config.tts_enabled:
            self.voice.stop_speaking()

    def _toggle_mic(self) -> None:
        if self._listening:
            self.voice.stop_listening()
            self._listening = False
            self.btn_mic.setText("Mic")
            self.core_widget.set_state("idle", "Processing voice...")
            return

        if not self.voice.capabilities.stt_available:
            QMessageBox.information(
                self,
                "Offline Speech-to-Text Not Installed",
                f"{self.voice.capabilities.stt_note}\n\n"
                f"TTS (spoken output) IS ready via: {self.voice.capabilities.tts_backend}.",
            )
            return

        self._listening = True
        self.btn_mic.setText("Stop")
        self.core_widget.set_state("listening", "Listening via microphone...")
        self.voice.record_and_transcribe_async(
            model_size=self.config.stt_model_size,
            on_level=lambda lvl: self.core_widget.set_audio_level(lvl),
            on_result=self._on_stt_result,
            on_error=self._on_stt_error,
        )

    def _on_stt_result(self, text: str) -> None:
        self._listening = False
        self.btn_mic.setText("Mic")
        self.core_widget.set_state("idle", "Transcription ready")
        if text:
            self.input_box.setPlainText(text)
            self.send_message()

    def _on_stt_error(self, err: str) -> None:
        self._listening = False
        self.btn_mic.setText("Mic")
        self.core_widget.set_state("error", "Mic unavailable")
        self._log_activity(err)

    # ── Dialogs & Helpers ────────────────────────────────────────────────────

    def open_settings(self) -> None:
        dlg = SettingsDialog(self.config, self._models, self.voice.capabilities, self.theme, self)
        dlg.setStyleSheet(build_stylesheet(self.theme))
        if dlg.exec() == SettingsDialog.Accepted:
            self.config = dlg.result_config()
            self.storage.save_config(self.config)
            self.client.update_endpoint(
                self.config.lm_studio_url,
                self.config.context_length,
                self.config.load_timeout_seconds,
                self.config.request_timeout_seconds,
            )
            self.router.update_config(self.config)
            self._apply_theme(self.config.theme)
            self.btn_tts.setText("Voice ON" if self.config.tts_enabled else "Voice OFF")
            self._update_model_displays()
            self.refresh_models()

    def open_memory_dialog(self) -> None:
        emb = self.router.resolve_embedding_model(self._models)
        dlg = MemoryDialog(
            self.memory,
            emb.id if emb else "",
            on_status=self._log_activity,
            parent=self,
        )
        dlg.setStyleSheet(build_stylesheet(self.theme))
        dlg.exec()
        self._update_model_displays()

    def _log_activity(self, text: str) -> None:
        self.lbl_activity.setText(text)

    def closeEvent(self, event) -> None:  # noqa: N802
        self._stop_event.set()
        self.voice.stop_speaking()
        self.voice.stop_listening()
        self.monitor.stop()
        self.storage.close()
        super().closeEvent(event)
