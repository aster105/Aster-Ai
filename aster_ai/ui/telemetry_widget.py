"""Live CPU, GPU, VRAM, and RAM telemetry card for the right inspector panel."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QVBoxLayout,
    QWidget,
)

from ..monitor import HardwareStats
from .theme import ThemePalette


class _GaugeRow(QWidget):
    def __init__(self, label: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 2)
        layout.setSpacing(3)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        self.lbl_name = QLabel(label)
        self.lbl_name.setStyleSheet("font-size: 11px; font-weight: 600;")
        self.lbl_value = QLabel("—")
        self.lbl_value.setStyleSheet('font-family: "Consolas", monospace; font-size: 11px;')
        top.addWidget(self.lbl_name)
        top.addStretch()
        top.addWidget(self.lbl_value)

        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.bar.setValue(0)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(7)
        self._last_text: str | None = None
        self._last_bar_value = -1
        self._last_bar_color: str | None = None

        layout.addLayout(top)
        layout.addWidget(self.bar)

    def update_metric(self, percent: float | None, text: str, bar_color: str) -> None:
        if text != self._last_text:
            self.lbl_value.setText(text)
            self._last_text = text
        val = int(max(0, min(100, percent))) if percent is not None else 0
        if val != self._last_bar_value:
            self.bar.setValue(val)
            self._last_bar_value = val
        if bar_color != self._last_bar_color:
            self.bar.setStyleSheet(f"QProgressBar::chunk {{ background-color: {bar_color}; border-radius: 3px; }}")
            self._last_bar_color = bar_color

    def invalidate_style_cache(self) -> None:
        self._last_bar_color = None


class TelemetryWidget(QFrame):
    """Displays real CPU, RAM, GPU, and VRAM metrics with threshold color coding."""

    def __init__(self, theme: ThemePalette, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        self._theme = theme

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(6)

        hdr = QLabel("SYSTEM TELEMETRY")
        hdr.setObjectName("SectionTitle")
        layout.addWidget(hdr)

        self.cpu_row = _GaugeRow("CPU")
        self.ram_row = _GaugeRow("RAM")
        self.gpu_row = _GaugeRow("GPU")
        self.vram_row = _GaugeRow("VRAM")
        layout.addWidget(self.cpu_row)
        layout.addWidget(self.ram_row)
        layout.addWidget(self.gpu_row)
        layout.addWidget(self.vram_row)

        self.lbl_hw = QLabel("Detecting hardware...")
        self.lbl_hw.setObjectName("Muted")
        self.lbl_hw.setWordWrap(True)
        self.lbl_hw.setAlignment(Qt.AlignLeft)
        layout.addWidget(self.lbl_hw)
        self._last_hw_text = "Detecting hardware..."

    def set_theme(self, theme: ThemePalette) -> None:
        if theme == self._theme:
            return
        self._theme = theme
        for row in (self.cpu_row, self.ram_row, self.gpu_row, self.vram_row):
            row.invalidate_style_cache()

    def _color_for(self, pct: float | None) -> str:
        if pct is None:
            return self._theme.text_muted
        if pct >= 88:
            return self._theme.danger
        if pct >= 70:
            return self._theme.warn
        return self._theme.accent

    def update_stats(self, s: HardwareStats) -> None:
        self.cpu_row.update_metric(
            s.cpu_percent, f"{s.cpu_percent:4.1f}%", self._color_for(s.cpu_percent)
        )
        self.ram_row.update_metric(
            s.ram_percent,
            f"{s.ram_used_gb:.1f}/{s.ram_total_gb:.1f} GB",
            self._color_for(s.ram_percent),
        )
        if s.gpu_percent is not None:
            self.gpu_row.update_metric(
                s.gpu_percent, f"{s.gpu_percent:4.1f}%", self._color_for(s.gpu_percent)
            )
        else:
            self.gpu_row.update_metric(None, "N/A", self._theme.text_muted)

        if s.vram_used_mb is not None and s.vram_total_mb and s.vram_total_mb > 0:
            v_pct = (s.vram_used_mb / s.vram_total_mb) * 100.0
            self.vram_row.update_metric(
                v_pct,
                f"{s.vram_used_mb / 1024:.2f}/{s.vram_total_mb / 1024:.1f} GB",
                self._color_for(v_pct),
            )
        else:
            self.vram_row.update_metric(None, "N/A", self._theme.text_muted)

        cpu_short = s.cpu_name.replace("with Radeon Graphics", "").strip() if s.cpu_name else "CPU"
        gpu_short = s.gpu_name.replace("AMD ", "").replace("(TM) ", "").strip() if s.gpu_name else "GPU"
        hw_text = f"{cpu_short}\n{gpu_short} · {s.gpu_status}"
        if hw_text != self._last_hw_text:
            self.lbl_hw.setText(hw_text)
            self._last_hw_text = hw_text
