"""Animated futuristic central AI core widget powered by QPainter."""

from __future__ import annotations

import math
from typing import List

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QPainter,
    QPen,
    QRadialGradient,
)
from PySide6.QtWidgets import QWidget

from .theme import ThemePalette


class AICoreWidget(QWidget):
    """Animated holographic AI core reacting to assistant state and audio/token pulses."""

    STATE_LABELS = {
        "idle": "STANDBY",
        "loading": "LOADING MODEL",
        "thinking": "REASONING",
        "streaming": "TRANSMITTING",
        "listening": "LISTENING",
        "speaking": "VOCALIZING",
        "error": "ALERT",
    }

    def __init__(self, theme: ThemePalette, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._theme = theme
        self._state = "idle"
        self._subtitle = "Ready for local inference"
        self._phase = 0.0
        self._angle_outer = 0.0
        self._angle_mid = 0.0
        self._angle_inner = 0.0
        self._energy = 0.15
        self._target_energy = 0.15
        self._bars: List[float] = [0.1] * 36

        self.setMinimumHeight(184)
        self.setMaximumHeight(236)

        self._timer = QTimer(self)
        self._timer.setInterval(33)  # ~30 FPS, gentle on Ryzen 5 5600H & 8GB RAM
        self._timer.timeout.connect(self._tick)
        self._timer.start()

    def set_refresh_rate(self, hz: int) -> None:
        """Set animation cadence, preserving a conservative 5–30 Hz range."""
        self._timer.setInterval(round(1000 / max(5, min(30, int(hz)))))

    def set_theme(self, theme: ThemePalette) -> None:
        self._theme = theme
        self.update()

    def set_state(self, state: str, subtitle: str = "") -> None:
        self._state = state.lower() if state else "idle"
        if subtitle:
            self._subtitle = subtitle
        elif self._state == "idle":
            self._subtitle = "Offline Neural Core Online"
        self.update()

    def pulse(self, amount: float = 0.85) -> None:
        """Inject energy impulse on streamed tokens or mic amplitude."""
        self._target_energy = max(self._target_energy, min(1.0, float(amount)))

    def set_audio_level(self, level: float) -> None:
        self._target_energy = max(0.18, min(1.0, float(level)))

    def _tick(self) -> None:
        if self.isMinimized() or not self.isVisible():
            return
        speed_map = {
            "idle": (0.35, -0.55, 0.9),
            "loading": (1.6, -2.4, 3.2),
            "thinking": (1.1, -1.7, 2.5),
            "streaming": (0.95, -1.5, 2.1),
            "listening": (0.8, -1.2, 1.8),
            "speaking": (0.9, -1.35, 1.9),
            "error": (0.2, -0.2, 0.4),
        }
        so, sm, si = speed_map.get(self._state, speed_map["idle"])
        self._angle_outer = (self._angle_outer + so) % 360.0
        self._angle_mid = (self._angle_mid + sm) % 360.0
        self._angle_inner = (self._angle_inner + si) % 360.0
        self._phase += 0.09 if self._state != "idle" else 0.045

        base = {
            "idle": 0.16,
            "loading": 0.58,
            "thinking": 0.48,
            "streaming": 0.55,
            "listening": 0.52,
            "speaking": 0.50,
            "error": 0.35,
        }.get(self._state, 0.16)
        self._energy += (self._target_energy - self._energy) * 0.2
        self._target_energy += (base - self._target_energy) * 0.08

        for i in range(len(self._bars)):
            wave = 0.5 + 0.5 * math.sin(self._phase * 2.1 + i * 0.52)
            wave2 = 0.5 + 0.5 * math.cos(self._phase * 1.3 - i * 0.31)
            target = (0.10 + self._energy * (0.45 * wave + 0.45 * wave2))
            self._bars[i] += (target - self._bars[i]) * 0.28

        self.update()

    def _accent_colors(self) -> tuple[QColor, QColor]:
        if self._state == "error":
            return QColor(255, 65, 92), QColor(255, 150, 60)
        r1, g1, b1 = self._theme.accent_rgb
        r2, g2, b2 = self._theme.accent2_rgb
        return QColor(r1, g1, b1), QColor(r2, g2, b2)

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setRenderHint(QPainter.TextAntialiasing, True)

        w, h = self.width(), self.height()
        cx, cy = w * 0.5, h * 0.39
        radius = max(32.0, min(w, h) * 0.27)
        c1, c2 = self._accent_colors()

        # Subtle background radial aura
        aura = QRadialGradient(QPointF(cx, cy), radius * 2.2)
        a_col = QColor(c1)
        a_col.setAlpha(int(36 + self._energy * 38))
        aura.setColorAt(0.0, a_col)
        aura.setColorAt(0.45, QColor(c2.red(), c2.green(), c2.blue(), 18))
        aura.setColorAt(1.0, QColor(0, 0, 0, 0))
        p.fillRect(self.rect(), QBrush(aura))

        # Horizontal HUD guide hairlines
        line_col = QColor(c1.red(), c1.green(), c1.blue(), 42)
        p.setPen(QPen(line_col, 1.0))
        span = min(w * 0.42, radius * 3.6)
        p.drawLine(QPointF(cx - span, cy), QPointF(cx - radius * 1.45, cy))
        p.drawLine(QPointF(cx + radius * 1.45, cy), QPointF(cx + span, cy))

        # Outer calibration tick ring
        outer_r = radius * 1.32
        p.save()
        p.translate(cx, cy)
        p.rotate(self._angle_outer * 0.35)
        for i in range(48):
            major = (i % 6 == 0)
            tick_col = QColor(c1.red(), c1.green(), c1.blue(), 160 if major else 65)
            p.setPen(QPen(tick_col, 1.6 if major else 0.9))
            r_in = outer_r - (7 if major else 3.5)
            p.drawLine(QPointF(r_in, 0), QPointF(outer_r, 0))
            p.rotate(360.0 / 48.0)
        p.restore()

        # Outer segmented arc
        arc_r = radius * 1.15
        arc_rect = QRectF(cx - arc_r, cy - arc_r, arc_r * 2, arc_r * 2)
        p.setPen(QPen(QColor(c1.red(), c1.green(), c1.blue(), 185), 2.4, Qt.SolidLine, Qt.RoundCap))
        for start_deg, span_deg in ((0, 72), (120, 65), (240, 82)):
            p.drawArc(arc_rect, int((start_deg + self._angle_outer) * 16), int(span_deg * 16))

        # Radial equalizer / voice waveform halo
        eq_base = radius * 0.88
        n = len(self._bars)
        for i, val in enumerate(self._bars):
            theta = (i / n) * 2.0 * math.pi + math.radians(self._angle_mid * 0.2)
            bar_len = 3.0 + val * radius * 0.32
            x1 = cx + math.cos(theta) * eq_base
            y1 = cy + math.sin(theta) * eq_base
            x2 = cx + math.cos(theta) * (eq_base + bar_len)
            y2 = cy + math.sin(theta) * (eq_base + bar_len)
            bc = QColor(c1)
            bc.setAlpha(int(95 + val * 145))
            p.setPen(QPen(bc, 1.9, Qt.SolidLine, Qt.RoundCap))
            p.drawLine(QPointF(x1, y1), QPointF(x2, y2))

        # Counter-rotating mid orbital ring
        mid_r = radius * 0.80
        mid_rect = QRectF(cx - mid_r, cy - mid_r, mid_r * 2, mid_r * 2)
        p.setPen(QPen(QColor(c2.red(), c2.green(), c2.blue(), 200), 2.0, Qt.SolidLine, Qt.RoundCap))
        for start_deg, span_deg in ((15, 95), (150, 70), (265, 65)):
            p.drawArc(mid_rect, int((start_deg + self._angle_mid) * 16), int(span_deg * 16))

        # Orbiting energy nodes
        for k in range(3):
            theta = math.radians(self._angle_inner * 1.4 + k * 120.0)
            nx = cx + math.cos(theta) * mid_r
            ny = cy + math.sin(theta) * mid_r
            glow = QRadialGradient(QPointF(nx, ny), 8)
            glow.setColorAt(0.0, QColor(255, 255, 255, 240))
            glow.setColorAt(0.4, QColor(c1.red(), c1.green(), c1.blue(), 190))
            glow.setColorAt(1.0, QColor(c1.red(), c1.green(), c1.blue(), 0))
            p.setPen(Qt.NoPen)
            p.setBrush(QBrush(glow))
            p.drawEllipse(QPointF(nx, ny), 8, 8)

        # Inner reactor ring
        in_r = radius * 0.56
        in_rect = QRectF(cx - in_r, cy - in_r, in_r * 2, in_r * 2)
        p.setPen(QPen(QColor(c1.red(), c1.green(), c1.blue(), 130), 1.4))
        p.setBrush(Qt.NoBrush)
        p.drawEllipse(in_rect)

        # Pulsing core nucleus
        pulse_scale = 1.0 + 0.08 * math.sin(self._phase * 2.2) + self._energy * 0.14
        core_r = radius * 0.42 * pulse_scale
        nuc = QRadialGradient(QPointF(cx, cy), core_r * 1.45)
        nuc.setColorAt(0.0, QColor(255, 255, 255, 240))
        nuc.setColorAt(0.32, QColor(c1.red(), c1.green(), c1.blue(), 220))
        nuc.setColorAt(0.68, QColor(c2.red(), c2.green(), c2.blue(), 120))
        nuc.setColorAt(1.0, QColor(c2.red(), c2.green(), c2.blue(), 0))
        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(nuc))
        p.drawEllipse(QPointF(cx, cy), core_r * 1.45, core_r * 1.45)

        # Crisp center geometric core diamond
        p.save()
        p.translate(cx, cy)
        p.rotate(self._angle_inner * 0.55)
        s = radius * 0.20
        p.setPen(QPen(QColor(255, 255, 255, 225), 1.4))
        p.setBrush(QColor(c1.red(), c1.green(), c1.blue(), 80))
        p.drawPolygon([QPointF(0, -s), QPointF(s, 0), QPointF(0, s), QPointF(-s, 0)])
        p.restore()

        # State label cleanly separated below core halo
        label = self.STATE_LABELS.get(self._state, self._state.upper())
        font_state = QFont("Segoe UI", 10, QFont.Bold)
        font_state.setLetterSpacing(QFont.AbsoluteSpacing, 3.0)
        p.setFont(font_state)
        p.setPen(c1)
        p.drawText(QRectF(0, h - 42, w, 18), Qt.AlignCenter, label)

        font_sub = QFont("Segoe UI", 9)
        p.setFont(font_sub)
        p.setPen(QColor(self._theme.text_muted))
        p.drawText(QRectF(12, h - 22, w - 24, 16), Qt.AlignCenter, self._subtitle)
