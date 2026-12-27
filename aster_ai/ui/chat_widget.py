"""Streaming chat bubbles and scrollable transcript view with rich markdown/code formatting."""

from __future__ import annotations

import html
import re
from typing import List, Optional

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QTextCursor
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QPlainTextEdit,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from .theme import ThemePalette


def render_message_html(text: str, theme: ThemePalette) -> str:
    """Convert lightweight markdown (fenced code blocks, inline code, bold, italics) to safe Qt HTML."""
    raw = text or ""
    parts: List[str] = []
    fence_re = re.compile(r"```([a-zA-Z0-9_+\-]*)\n?([\s\S]*?)```", re.MULTILINE)
    pos = 0

    def _fmt_inline(segment: str) -> str:
        esc = html.escape(segment)
        esc = re.sub(
            r"`([^`\n]+)`",
            lambda m: (
                f'<code style="background:{theme.code_bg}; color:{theme.accent_bright}; '
                f'font-family:Consolas,monospace; padding:1px 4px;">{m.group(1)}</code>'
            ),
            esc,
        )
        esc = re.sub(r"\*\*([^\*\n]+)\*\*", r"<b>\1</b>", esc)
        esc = re.sub(r"(?<!\*)\*([^\*\n]+)\*(?!\*)", r"<i>\1</i>", esc)
        esc = esc.replace("\n", "<br>")
        return esc

    for m in fence_re.finditer(raw):
        before = raw[pos : m.start()]
        if before:
            parts.append(_fmt_inline(before))
        lang = html.escape(m.group(1).strip() or "code")
        code = html.escape(m.group(2).rstrip("\n"))
        parts.append(
            f'<div style="margin:6px 0; background:{theme.code_bg}; border:1px solid {theme.border}; '
            f'border-radius:6px; padding:8px 10px;">'
            f'<div style="color:{theme.accent}; font-size:10px; font-family:Consolas,monospace; '
            f'margin-bottom:4px;">{lang.upper()}</div>'
            f'<pre style="margin:0; font-family:Consolas,monospace; font-size:12px; '
            f'color:{theme.text_primary}; white-space:pre-wrap;">{code}</pre></div>'
        )
        pos = m.end()

    tail = raw[pos:]
    if tail:
        parts.append(_fmt_inline(tail))

    return "".join(parts) if parts else ""


class MessageBubble(QFrame):
    """Single message card inside the chat stream."""

    def __init__(
        self,
        role: str,
        content: str,
        theme: ThemePalette,
        model_id: str = "",
        routing_label: str = "",
        routing_reason: str = "",
        duration_ms: int = 0,
        parent: QWidget | None = None,
        reasoning: str = "",
    ) -> None:
        super().__init__(parent)
        self.role = role
        self._raw_text = content
        self._theme = theme
        self._model_id = model_id
        self._routing_label = routing_label
        self._routing_reason = routing_reason
        self._duration_ms = duration_ms

        obj_name = {
            "user": "UserBubble",
            "assistant": "AssistantBubble",
            "tool": "ToolBubble",
        }.get(role, "AssistantBubble")
        self.setObjectName(obj_name)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(13, 9, 13, 9)
        outer.setSpacing(5)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(8)

        if role == "user":
            who_text = "YOU"
            who_color = theme.accent_bright
        elif role == "tool":
            who_text = "APPROVED TOOL"
            who_color = theme.ok
        else:
            who_text = "ASTER AI"
            who_color = theme.accent

        self.lbl_who = QLabel(who_text)
        self.lbl_who.setStyleSheet(
            f"color: {who_color}; font-size: 10px; font-weight: 700; letter-spacing: 1.4px;"
        )
        header.addWidget(self.lbl_who)

        self.lbl_meta = QLabel()
        self.lbl_meta.setObjectName("Muted")
        self.lbl_meta.setStyleSheet(f"color: {theme.text_muted}; font-size: 10px;")
        header.addWidget(self.lbl_meta)
        header.addStretch()

        self.btn_copy = QPushButton("Copy")
        self.btn_copy.setFixedHeight(21)
        self.btn_copy.setStyleSheet(
            f"font-size: 10px; padding: 1px 7px; border-radius: 5px; color: {theme.text_muted};"
        )
        self.btn_copy.clicked.connect(lambda: QApplication.clipboard().setText(self._raw_text))
        header.addWidget(self.btn_copy)

        self.lbl_body = QLabel()
        self.lbl_body.setTextFormat(Qt.RichText)
        self.lbl_body.setWordWrap(True)
        self.lbl_body.setTextInteractionFlags(
            Qt.TextSelectableByMouse | Qt.TextSelectableByKeyboard
        )
        self.lbl_body.setStyleSheet("font-size: 13px; line-height: 1.45;")

        self.btn_reasoning = QPushButton("Show reasoning")
        self.btn_reasoning.setCheckable(True)
        self.btn_reasoning.setVisible(False)
        self.btn_reasoning.setFixedHeight(22)
        self.btn_reasoning.setStyleSheet("font-size: 10px; padding: 1px 7px; text-align: left;")
        self.btn_reasoning.toggled.connect(self._toggle_reasoning)
        self.txt_reasoning = QPlainTextEdit()
        self.txt_reasoning.setReadOnly(True)
        self.txt_reasoning.setMaximumHeight(150)
        self.txt_reasoning.setVisible(False)
        self.txt_reasoning.setStyleSheet("font-family: Consolas, monospace; font-size: 11px;")

        outer.addLayout(header)
        outer.addWidget(self.lbl_body)
        outer.addWidget(self.btn_reasoning)
        outer.addWidget(self.txt_reasoning)

        self._refresh_meta()
        self._refresh_body()
        if reasoning:
            self.set_reasoning_text(reasoning)

    def _refresh_meta(self) -> None:
        bits: List[str] = []
        if self._model_id:
            bits.append(self._model_id.split("/")[-1])
        if self._routing_label:
            bits.append(self._routing_label)
        if self._duration_ms > 0:
            bits.append(f"{self._duration_ms / 1000.0:.2f}s")
        self.lbl_meta.setText(" · ".join(bits))
        if self._routing_reason:
            self.lbl_meta.setToolTip(self._routing_reason)

    def _refresh_body(self) -> None:
        if not self._raw_text and self.role == "assistant":
            self.lbl_body.setText(
                f'<span style="color:{self._theme.text_muted};"><i>Generating response...</i></span>'
            )
        else:
            self.lbl_body.setText(render_message_html(self._raw_text, self._theme))

    def set_text(self, text: str) -> None:
        self._raw_text = text
        self._refresh_body()

    def append_text(self, delta: str) -> None:
        self._raw_text += delta
        self._refresh_body()

    def set_stats(self, duration_ms: int, model_id: str = "") -> None:
        self._duration_ms = duration_ms
        if model_id:
            self._model_id = model_id
        self._refresh_meta()

    def append_reasoning_text(self, text: str) -> None:
        if not text:
            return
        cursor = self.txt_reasoning.textCursor()
        cursor.movePosition(QTextCursor.End)
        self.txt_reasoning.setTextCursor(cursor)
        self.txt_reasoning.insertPlainText(text)
        self.btn_reasoning.setText(f"Show reasoning ({len(self.txt_reasoning.toPlainText())} chars)")
        self.btn_reasoning.setVisible(True)

    def set_reasoning_text(self, text: str) -> None:
        """Restore persisted reasoning into the collapsed panel without duplicating it."""
        reasoning = text or ""
        self.txt_reasoning.setPlainText(reasoning)
        if not reasoning:
            if self.btn_reasoning.isChecked():
                self.btn_reasoning.blockSignals(True)
                self.btn_reasoning.setChecked(False)
                self.btn_reasoning.blockSignals(False)
            self.txt_reasoning.setVisible(False)
            self.btn_reasoning.setText("Show reasoning")
            self.btn_reasoning.setVisible(False)
            return
        expanded = self.btn_reasoning.isChecked()
        self.txt_reasoning.setVisible(expanded)
        self.btn_reasoning.setText(
            f"{'Hide' if expanded else 'Show'} reasoning ({len(reasoning)} chars)"
        )
        self.btn_reasoning.setVisible(True)

    def _toggle_reasoning(self, expanded: bool) -> None:
        self.txt_reasoning.setVisible(expanded)
        self.btn_reasoning.setText(
            f"Hide reasoning ({len(self.txt_reasoning.toPlainText())} chars)" if expanded
            else f"Show reasoning ({len(self.txt_reasoning.toPlainText())} chars)"
        )

    def set_theme(self, theme: ThemePalette) -> None:
        self._theme = theme
        who_color = (
            theme.accent_bright
            if self.role == "user"
            else (theme.ok if self.role == "tool" else theme.accent)
        )
        self.lbl_who.setStyleSheet(
            f"color: {who_color}; font-size: 10px; font-weight: 700; letter-spacing: 1.4px;"
        )
        self.lbl_meta.setStyleSheet(f"color: {theme.text_muted}; font-size: 10px;")
        self._refresh_body()

    @property
    def raw_text(self) -> str:
        return self._raw_text

    @property
    def raw_reasoning(self) -> str:
        return self.txt_reasoning.toPlainText()


class ChatTranscriptView(QScrollArea):
    """Scrollable container displaying chat message bubbles with smooth auto-scroll."""

    def __init__(self, theme: ThemePalette, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._theme = theme
        self._bubbles: List[MessageBubble] = []

        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._scroll_timer = QTimer(self)
        self._scroll_timer.setSingleShot(True)
        self._scroll_timer.setInterval(15)
        self._scroll_timer.timeout.connect(self._scroll_now)

        self._container = QWidget()
        self._container.setStyleSheet("background: transparent;")
        self._layout = QVBoxLayout(self._container)
        self._layout.setContentsMargins(16, 12, 16, 12)
        self._layout.setSpacing(10)
        self._layout.addStretch()

        self._empty_label = QLabel(
            "ASTER AI is online and ready.\n"
            "Messages automatically route to Gemma 4 E2B, Phi-4 Mini Reasoning, "
            "Qwen 2.5 Coder 3B, or FunctionGemma 270M."
        )
        self._empty_label.setAlignment(Qt.AlignCenter)
        self._empty_label.setWordWrap(True)
        self._empty_label.setStyleSheet(
            f"color: {theme.text_muted}; font-size: 12px; padding: 36px 24px;"
        )
        self._layout.insertWidget(0, self._empty_label)

        self.setWidget(self._container)

    def clear_messages(self) -> None:
        for b in self._bubbles:
            b.deleteLater()
        self._bubbles.clear()
        self._empty_label.setVisible(True)

    def add_message(
        self,
        role: str,
        content: str,
        model_id: str = "",
        routing_label: str = "",
        routing_reason: str = "",
        duration_ms: int = 0,
        reasoning: str = "",
    ) -> MessageBubble:
        self._empty_label.setVisible(False)
        bubble = MessageBubble(
            role=role,
            content=content,
            theme=self._theme,
            model_id=model_id,
            routing_label=routing_label,
            routing_reason=routing_reason,
            duration_ms=duration_ms,
            reasoning=reasoning,
        )
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        if role == "user":
            row.addStretch(1)
            row.addWidget(bubble, 5)
        else:
            row.addWidget(bubble, 6)
            row.addStretch(1)

        wrapper = QWidget()
        wrapper.setStyleSheet("background: transparent;")
        wrapper.setLayout(row)
        # Insert before trailing stretch
        self._layout.insertWidget(self._layout.count() - 1, wrapper)
        self._bubbles.append(bubble)
        self.scroll_to_bottom()
        return bubble

    def scroll_to_bottom(self) -> None:
        # A single-shot timer coalesces repeated requests during a streamed response.
        if not self._scroll_timer.isActive():
            self._scroll_timer.start()

    def _scroll_now(self) -> None:
        self.verticalScrollBar().setValue(self.verticalScrollBar().maximum())

    def set_theme(self, theme: ThemePalette) -> None:
        self._theme = theme
        self._empty_label.setStyleSheet(
            f"color: {theme.text_muted}; font-size: 12px; padding: 36px 24px;"
        )
        for b in self._bubbles:
            b.set_theme(theme)

    def last_assistant_bubble(self) -> Optional[MessageBubble]:
        for b in reversed(self._bubbles):
            if b.role == "assistant":
                return b
        return None
