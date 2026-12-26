"""Settings, Manual Model Selection, Memory Manager, and Explicit Permission dialogs."""

from __future__ import annotations

import copy
import json
from typing import Callable, List

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..config import ROLE_LABELS, AppConfig
from ..llm_client import ModelInfo
from ..memory import SemanticMemory
from ..tools import ToolCallRequest
from ..voice import VoiceCapabilities
from .theme import ThemePalette


class SettingsDialog(QDialog):
    """Tabbed configuration dialog covering LM Studio, routing, memory, voice, and safety."""

    def __init__(
        self,
        config: AppConfig,
        discovered_models: List[ModelInfo],
        voice_caps: VoiceCapabilities,
        theme: ThemePalette,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("ASTER AI — Settings & Model Control")
        self.resize(620, 520)
        self._cfg = copy.deepcopy(config)
        self._models = discovered_models
        self._theme = theme

        layout = QVBoxLayout(self)
        tabs = QTabWidget()
        tabs.addTab(self._build_models_tab(), "Connection & Models")
        tabs.addTab(self._build_routing_tab(), "Routing & Context")
        tabs.addTab(self._build_memory_tab(), "Semantic Memory")
        tabs.addTab(self._build_voice_safety_tab(voice_caps), "Voice & Safety")
        layout.addWidget(tabs)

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

    def _build_models_tab(self) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)
        form.setContentsMargins(16, 16, 16, 16)
        form.setSpacing(10)

        self.ed_url = QLineEdit(self._cfg.lm_studio_url)
        form.addRow("LM Studio URL (localhost only):", self.ed_url)

        self.cb_theme = QComboBox()
        self.cb_theme.addItem("JARVIS (Blue)", "jarvis")
        self.cb_theme.addItem("ULTRON (Red)", "ultron")
        idx = self.cb_theme.findData(self._cfg.theme)
        if idx >= 0:
            self.cb_theme.setCurrentIndex(idx)
        form.addRow("Interface Theme:", self.cb_theme)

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
        safety_note.setStyleSheet(f"color: {self._theme.warn}; font-size: 11px;")
        form.addRow("Safety:", safety_note)
        return w

    def _on_save(self) -> None:
        self._cfg.lm_studio_url = self.ed_url.text().strip()
        self._cfg.theme = self.cb_theme.currentData()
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
        self._cfg.max_response_tokens = self.sp_max_tok.value()
        self._cfg.temperature = self.sp_temp.value()
        self._cfg.system_prompt = self.ed_system.toPlainText().strip()
        self._cfg.memory_enabled = self.chk_mem.isChecked()
        self._cfg.memory_auto_index = self.chk_mem_auto.isChecked()
        self._cfg.memory_embedding_role = self.cb_emb_role.currentData()
        self._cfg.memory_top_k = self.sp_mem_k.value()
        self._cfg.memory_min_score = self.sp_mem_min.value()
        self._cfg.unload_embedding_after_use = self.chk_unload_emb.isChecked()
        self._cfg.tts_enabled = self.chk_tts.isChecked()
        self._cfg.tts_rate = self.sp_tts_rate.value()
        self._cfg.tts_volume = self.sp_tts_vol.value()
        self._cfg.tools_enabled = self.chk_tools.isChecked()
        self.accept()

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
        layout.addLayout(top)

        add_row = QHBoxLayout()
        self.ed_new = QLineEdit()
        self.ed_new.setPlaceholderText("Add a persistent fact (e.g., My GPU is AMD Radeon RX 6500M 4GB)...")
        btn_add = QPushButton("Remember")
        btn_add.setObjectName("PrimaryBtn")
        btn_add.clicked.connect(self._add_fact)
        add_row.addWidget(self.ed_new, 1)
        add_row.addWidget(btn_add)
        layout.addLayout(add_row)

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["ID", "Kind", "Model", "Memory Text"])
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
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
        bottom.addStretch()
        btn_close = QPushButton("Close")
        btn_close.clicked.connect(self.accept)
        bottom.addWidget(btn_close)
        layout.addLayout(bottom)

        self._refresh()

    def _refresh(self) -> None:
        items = self._memory.list_all()
        self.table.setRowCount(len(items))
        for row_idx, item in enumerate(items):
            self.table.setItem(row_idx, 0, QTableWidgetItem(str(item.id)))
            self.table.setItem(row_idx, 1, QTableWidgetItem(item.kind))
            self.table.setItem(row_idx, 2, QTableWidgetItem(item.embedding_model))
            self.table.setItem(row_idx, 3, QTableWidgetItem(item.text))

    def _add_fact(self) -> None:
        text = self.ed_new.text().strip()
        if not text:
            return
        if not self._emb_model:
            QMessageBox.warning(self, "No Embedding Model", "Connect LM Studio with an embedding model first.")
            return
        try:
            self._memory.add_memory(text, self._emb_model, kind="fact", status_cb=self._on_status)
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

    def _reindex(self) -> None:
        if not self._emb_model:
            QMessageBox.warning(self, "No Embedding Model", "No embedding model is available.")
            return
        try:
            count = self._memory.reindex_all(self._emb_model, status_cb=self._on_status)
            self._refresh()
            QMessageBox.information(self, "Re-index Complete", f"Re-embedded {count} memories with {self._emb_model}.")
        except Exception as exc:
            QMessageBox.critical(self, "Re-index Failed", str(exc))
