"""Lightweight, state-driven 2D circular dot-matrix core."""
from __future__ import annotations

import math
import time
from collections import deque

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, QElapsedTimer, QEvent, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPixmap
from PySide6.QtWidgets import QWidget

from .theme import ThemePalette


class AICoreWidget(QWidget):
    """Fixed Cartesian dot field with cached sprites and eased state transitions."""

    activity_changed = Signal(str, str)
    DIAGNOSTIC_BUFFER_SIZE = 120
    MISSED_FRAME_TOLERANCE = 1.15

    STATE_LABELS = {
        "startup": "STARTUP", "standby": "STANDBY", "idle": "STANDBY",
        "listening": "LISTENING", "transcribing": "TRANSCRIBING",
        "preparing": "PREPARING AUDIO", "preparing_audio": "PREPARING AUDIO",
        "loading_whisper": "LOADING WHISPER", "recording": "RECORDING",
        "loading": "MODEL LOADING", "model_loading": "MODEL LOADING",
        "processing": "PROCESSING", "thinking": "PROCESSING",
        "reasoning": "REASONING", "generating": "GENERATING",
        "streaming": "GENERATING", "speaking": "SPEAKING",
        "error": "ERROR", "offline": "OFFLINE",
    }
    PATTERNS = ("radial", "scan", "ring", "orbit", "diagonal", "intersect", "flow", "pulse")
    # base brightness, wave intensity, wave speed, breathing, warning-red mix, dot scale, pattern
    PROFILES = {
        "startup": (.18, .74, .62, .010, 0.0, .92, "radial"),
        "standby": (.27, .14, .22, .045, 0.0, .96, "pulse"),
        "listening": (.32, .76, .86, .012, 0.0, 1.00, "ring"),
        "recording": (.32, .76, .86, .012, 0.0, 1.00, "ring"),
        "preparing": (.28, .34, .42, .010, 0.0, .94, "scan"),
        "preparing_audio": (.28, .34, .42, .010, 0.0, .94, "scan"),
        "transcribing": (.33, .61, .55, .008, 0.0, .96, "scan"),
        "loading_whisper": (.29, .70, .72, .008, 0.0, 1.00, "orbit"),
        "model_loading": (.29, .70, .72, .008, 0.0, 1.00, "orbit"),
        "processing": (.38, .50, .62, .010, 0.0, 1.00, "diagonal"),
        "reasoning": (.40, .62, .78, .008, 0.0, 1.02, "intersect"),
        "generating": (.47, .72, 1.18, .010, 0.0, 1.04, "flow"),
        "speaking": (.46, .46, .78, .030, 0.0, 1.05, "pulse"),
        "error": (.31, .68, .47, .006, 1.0, 1.00, "pulse"),
        "offline": (.16, .10, .16, .018, 0.0, .90, "pulse"),
    }

    def __init__(self, theme: ThemePalette, parent=None):
        super().__init__(parent)
        self._theme = theme
        self._label_font = QFont("Segoe UI", 10, QFont.Bold)
        self._activity_font = QFont("Segoe UI", 9)
        self._activity_metrics = QFontMetrics(self._activity_font)
        self._activity_cache_key = None
        self._activity_cache_text = ""
        self._refresh_theme_colors()
        self._state = "startup"
        self._subtitle = "Starting local neural core…"
        self._phase = 0.0
        self._energy = .15
        self._target_energy = .15
        self._particle_count = 180
        self._particle_size = 2.0
        self._particle_glow = True
        self._glow_intensity = 1.0
        self._rotation_speed = 24.0  # Retained as the existing wave-speed setting.
        self._transition_duration_ms = 500
        self._reduced_motion = False
        self._audio_reactivity_enabled = True
        self._audio_sensitivity = 50
        self._audio_intensity = 1.0
        self._audio_smoothing_ms = 120
        self._audio_raw_rms = 0.0
        self._audio_raw_peak = 0.0
        self._audio_smoothed = 0.0
        self._audio_input_provider = None
        self._visual = self._profile_values("startup")
        self._transition_start = dict(self._visual)
        self._transition_start["patterns"] = dict(self._visual["patterns"])
        self._visual_target = self._profile_values("startup")
        self._transition_elapsed = self._transition_duration_ms
        self._active_patterns = (("radial", 1.0),)
        self._motion = {"wave_speed": .62, "wave_intensity": .74, "rotation": .55, "breathing": .010}
        self._motion_target = dict(self._motion)
        self._dot_grid = self._make_dot_grid(180)
        self._sprite_cache = {}
        self._sprite_table_cache = None
        self._wave_table = tuple(math.sin(2 * math.pi * i / 256) for i in range(256))
        self._wave_phases = self._make_wave_phases(self._dot_grid)
        self._frame_times = deque(maxlen=self.DIAGNOSTIC_BUFFER_SIZE)
        self._frame_intervals = deque(maxlen=self.DIAGNOSTIC_BUFFER_SIZE)
        self._paint_stamps = deque(maxlen=self.DIAGNOSTIC_BUFFER_SIZE)
        self._last_paint_start: float | None = None
        self.setMinimumHeight(184)
        self.setMaximumHeight(236)
        self._elapsed = QElapsedTimer()
        self._elapsed.start()
        self._last_ms = self._elapsed.elapsed()
        self._configured_fps = 30
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.PreciseTimer)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._tick)
        # Timer starts only when the widget is actually shown; hidden widgets
        # (including unopened settings previews) consume no animation timer.

    @staticmethod
    def _profile_values(state: str) -> dict:
        base, intensity, speed, breathing, red, size, pattern = AICoreWidget.PROFILES[state]
        return {"brightness": base, "wave_intensity": intensity, "wave_speed": speed,
                "breathing": breathing, "red_mix": red, "dot_scale": size,
                "patterns": {name: float(name == pattern) for name in AICoreWidget.PATTERNS}}

    @staticmethod
    def _make_dot_grid(count):
        """Precompute a uniform Cartesian lattice clipped to a full circular silhouette."""
        columns = max(8, int(math.sqrt(max(24, int(count)) * 4 / math.pi)))
        step = 2.0 / (columns - 1)
        return tuple((x, y, math.sqrt(x*x + y*y)) for row in range(columns)
                     for col in range(columns)
                     for x, y in [(-1 + col*step, -1 + row*step)] if x*x + y*y <= 1.0)

    @staticmethod
    def _make_wave_phases(points):
        phases = {name: [] for name in AICoreWidget.PATTERNS}
        for x, y, radius in points:
            values = {
                "radial": radius * 256 * .66,
                "scan": (y + 1) * 127.5,
                "ring": radius * 256 * 1.35,
                "orbit": (math.atan2(y, x) + math.pi) * (256 / (2 * math.pi)) + radius * 38,
                "diagonal": (x + y + 2) * 63.75,
                "intersect": (x + 1) * 127.5,
                "flow": (x + 1) * 127.5 + radius * 22,
                "pulse": 0.0,
            }
            for name in AICoreWidget.PATTERNS:
                phases[name].append(int(values[name]) & 255)
        return {name: tuple(values) for name, values in phases.items()}

    def sizeHint(self):  # noqa: N802
        """Return a preferred size so layout managers never collapse the core to 0×0."""
        from PySide6.QtCore import QSize
        return QSize(260, 260)

    def set_refresh_rate(self, hz: int) -> None:
        fps = max(5, min(60, int(hz)))
        old_fps = self._configured_fps
        old_interval = self._timer.interval()
        interval = round(1000 / fps)
        self._configured_fps = fps
        if interval != old_interval:
            self._timer.setInterval(interval)
        if interval != old_interval or fps != old_fps:
            # Avoid mixing intervals sampled against different frame deadlines.
            self._last_paint_start = None
            self._frame_times.clear()
            self._frame_intervals.clear()
            self._paint_stamps.clear()

    def set_particle_settings(self, count=180, size=2.0, glow=True, rotation_speed=24.0, fps=30):
        new_count = max(24, min(512, int(count)))
        new_size = max(.7, min(3.0, float(size)))
        new_glow = bool(glow)
        new_rotation = max(1.0, min(90.0, float(rotation_speed)))
        old_fps = self._configured_fps
        count_changed = new_count != self._particle_count
        sprite_changed = new_size != self._particle_size or new_glow != self._particle_glow
        rotation_changed = new_rotation != self._rotation_speed
        self._particle_count = new_count
        self._particle_size = new_size
        self._particle_glow = new_glow
        self._rotation_speed = new_rotation
        self.set_refresh_rate(fps)
        if count_changed:
            self._dot_grid = self._make_dot_grid(self._particle_count)
            self._wave_phases = self._make_wave_phases(self._dot_grid)
        if sprite_changed:
            self._sprite_cache.clear()
            self._sprite_table_cache = None
        if count_changed or sprite_changed or rotation_changed or old_fps != self._configured_fps:
            self.update()

    def set_transition_settings(self, duration_ms=500, reduced_motion=False):
        duration = max(0, min(3000, int(duration_ms)))
        reduced = bool(reduced_motion)
        changed = duration != self._transition_duration_ms or reduced != self._reduced_motion
        self._transition_duration_ms = duration
        self._reduced_motion = reduced
        if changed:
            # Changing motion preference should smoothly retarget the current state.
            self._set_visual_target(self._state)

    def set_audio_reactivity_settings(self, enabled=True, sensitivity=50, intensity=1.0, smoothing_ms=120):
        enabled = bool(enabled)
        sensitivity = max(0, min(100, int(sensitivity)))
        intensity = float(intensity)
        intensity = max(0.0, min(2.0, intensity)) if math.isfinite(intensity) else 1.0
        smoothing_ms = max(20, min(600, int(smoothing_ms)))
        changed = (enabled != self._audio_reactivity_enabled
                   or sensitivity != self._audio_sensitivity
                   or abs(intensity - self._audio_intensity) > 1e-9
                   or smoothing_ms != self._audio_smoothing_ms)
        self._audio_reactivity_enabled = enabled
        self._audio_sensitivity = sensitivity
        self._audio_intensity = intensity
        self._audio_smoothing_ms = smoothing_ms
        if not self._audio_reactivity_enabled:
            self._audio_raw_rms = self._audio_raw_peak = self._audio_smoothed = 0.0
        if changed:
            self.update()

    def set_audio_input_provider(self, provider) -> None:
        """Install a non-blocking scalar mailbox reader, polled only by the GUI timer."""
        self._audio_input_provider = provider

    @staticmethod
    def normalize_audio_amplitude(rms: float, peak: float, sensitivity: int = 50) -> float:
        """Map measured microphone levels to 0..1 above the configurable noise floor."""
        try:
            rms, peak = float(rms), float(peak)
            sensitivity = max(0, min(100, int(sensitivity)))
        except (TypeError, ValueError):
            return 0.0
        if not (math.isfinite(rms) and math.isfinite(peak)):
            return 0.0
        rms, peak = max(0.0, min(1.0, rms)), max(0.0, min(1.0, peak))
        signal = .72 * rms + .28 * peak
        floor = .006 + (100 - sensitivity) * .00054
        return max(0.0, min(1.0, (signal - floor) / max(.02, .40 - floor)))

    def set_audio_amplitude(self, rms: float, peak: float) -> None:
        """Accept raw microphone levels on the GUI thread; ignore all other states."""
        if not self._audio_reactivity_enabled or self._state not in ("listening", "recording"):
            self._audio_raw_rms = self._audio_raw_peak = 0.0
            return
        try:
            rms, peak = float(rms), float(peak)
            if not (math.isfinite(rms) and math.isfinite(peak)):
                rms = peak = 0.0
            self._audio_raw_rms = max(0.0, min(1.0, rms))
            self._audio_raw_peak = max(0.0, min(1.0, peak))
        except (TypeError, ValueError):
            self._audio_raw_rms = self._audio_raw_peak = 0.0

    @property
    def audio_visual_level(self) -> float:
        return self._audio_smoothed if self._audio_reactivity_enabled else 0.0

    def set_theme(self, theme):
        if theme == self._theme:
            return
        self._theme = theme
        self._refresh_theme_colors()
        self._sprite_cache.clear()
        self._sprite_table_cache = None
        self.update()

    def set_appearance_settings(self, glow_intensity=1.0):
        value = float(glow_intensity)
        value = max(0.0, min(2.0, value)) if math.isfinite(value) else 1.0
        if abs(value - self._glow_intensity) > .001:
            self._glow_intensity = value
            self._sprite_cache.clear()
            self._sprite_table_cache = None
            self.update()

    def set_state(self, state, subtitle=""):
        self._state = (state or "standby").lower()
        if self._state == "idle":
            self._state = "standby"
        if self._state not in self.PROFILES:
            # Existing voice/UI aliases map into a concrete animation state.
            aliases = {"loading": "model_loading", "thinking": "processing", "streaming": "generating",
                       }
            self._state = aliases.get(self._state, "processing")
        if self._state not in ("listening", "recording"):
            self._audio_raw_rms = self._audio_raw_peak = self._audio_smoothed = 0.0
        if subtitle:
            self._subtitle = subtitle
        elif self._state == "standby":
            self._subtitle = "Ready for local inference"
        self._set_visual_target(self._state)
        self.activity_changed.emit(self._state, self._subtitle)
        self.update()

    def _set_visual_target(self, state):
        target = self._profile_values(state if state in self.PROFILES else "processing")
        if self._reduced_motion:
            target["wave_intensity"] = min(target["wave_intensity"], .16)
            target["wave_speed"] = min(target["wave_speed"], .30)
            target["breathing"] = min(target["breathing"], .009)
        self._transition_start = dict(self._visual)
        self._visual_target = target
        self._transition_elapsed = 0.0
        # Legacy diagnostics/tests consume these profile values too.
        self._motion_target = {"wave_speed": target["wave_speed"], "wave_intensity": target["wave_intensity"],
                               "rotation": target["wave_speed"], "breathing": target["breathing"]}
        if self._transition_duration_ms == 0:
            self._visual = dict(target)
            self._transition_elapsed = 0.0
            self._update_active_patterns()

    def pulse(self, amount=.85):
        self._target_energy = max(self._target_energy, min(1.0, float(amount)))

    def set_audio_level(self, level):
        self.set_audio_amplitude(level, level)

    @staticmethod
    def clamp_frame_delta(delta_seconds: float) -> float:
        return max(0.0, min(0.10, float(delta_seconds)))

    def _update_active_patterns(self):
        self._active_patterns = tuple((name, weight) for name, weight in self._visual["patterns"].items() if weight > .001)

    def _advance_motion(self, dt: float):
        dt = self.clamp_frame_delta(dt)
        if self._transition_elapsed < self._transition_duration_ms:
            self._transition_elapsed = min(float(self._transition_duration_ms), self._transition_elapsed + dt * 1000)
            progress = self._transition_elapsed / max(1, self._transition_duration_ms)
            eased = progress * progress * (3 - 2 * progress)
            for key in ("brightness", "wave_intensity", "wave_speed", "breathing", "red_mix", "dot_scale"):
                self._visual[key] = self._transition_start[key] + (self._visual_target[key] - self._transition_start[key]) * eased
            for pattern in self.PATTERNS:
                self._visual["patterns"][pattern] = self._transition_start["patterns"][pattern] + (
                    self._visual_target["patterns"][pattern] - self._transition_start["patterns"][pattern]) * eased
            self._update_active_patterns()
        self._motion["wave_speed"] = self._visual["wave_speed"]
        self._motion["wave_intensity"] = self._visual["wave_intensity"]
        self._motion["rotation"] = self._visual["wave_speed"]
        self._motion["breathing"] = self._visual["breathing"]
        active_audio_state = self._audio_reactivity_enabled and self._state in ("listening", "recording")
        target_audio = self.normalize_audio_amplitude(
            self._audio_raw_rms, self._audio_raw_peak, self._audio_sensitivity
        ) if active_audio_state else 0.0
        smoothing = max(.02, self._audio_smoothing_ms / 1000.0)
        tau = max(.02, smoothing * (.45 if target_audio > self._audio_smoothed else 1.0))
        audio_blend = 1.0 - math.exp(-dt / tau) if dt > 0 else 0.0
        self._audio_smoothed += (target_audio - self._audio_smoothed) * audio_blend
        self._phase += dt * self._visual["wave_speed"] * self._rotation_speed / 24.0

    def _tick(self):
        if self.isMinimized() or not self.isVisible():
            return
        if self._audio_reactivity_enabled and self._state in ("listening", "recording") and self._audio_input_provider:
            try:
                self.set_audio_amplitude(*self._audio_input_provider())
            except Exception:
                self.set_audio_amplitude(0.0, 0.0)
        now = self._elapsed.elapsed()
        dt = self.clamp_frame_delta((now - self._last_ms) / 1000)
        self._last_ms = now
        self._advance_motion(dt)
        base = .50 if self._state not in ("standby", "offline") else .16
        self._energy += (self._target_energy - self._energy) * min(1, dt * 8)
        self._target_energy += (base - self._target_energy) * min(1, dt * 2)
        self.update()

    def _refresh_theme_colors(self):
        self._accent_color = QColor(*self._theme.accent_rgb)
        self._accent2_color = QColor(*self._theme.accent2_rgb)
        self._text_muted_color = QColor(self._theme.text_muted)

    def _accent_colors(self):
        return self._accent_color, self._accent2_color

    @staticmethod
    def core_radius(width: int, height: int) -> float:
        return max(24.0, min(width * .425, (height - 48) * .425) - 6)

    def _sprite(self, depth_bin, glow, color_bin=0, size_bin=2):
        key = (depth_bin, bool(glow), color_bin, size_bin, self._theme.accent_rgb,
               self._theme.accent2_rgb, self._particle_size, self._glow_intensity)
        cached = self._sprite_cache.get(key)
        if cached is not None:
            return cached
        c1, c2 = self._accent_colors()
        color = c1 if depth_bin >= 4 else c2
        red_mix = color_bin / 7.0
        warning_color = self._theme.danger_rgb
        color = QColor(round(color.red() * (1-red_mix) + warning_color[0] * red_mix),
                       round(color.green() * (1-red_mix) + warning_color[1] * red_mix),
                       round(color.blue() * (1-red_mix) + warning_color[2] * red_mix))
        pix = QPixmap(12, 12)
        pix.fill(Qt.transparent)
        painter = QPainter(pix)
        painter.setRenderHint(QPainter.Antialiasing)
        alpha = 55 + depth_bin * 35
        color.setAlpha(min(230, alpha))
        if glow:
            painter.setPen(Qt.NoPen)
            glow_alpha = round(max(8, alpha // 10) * min(2.0, self._glow_intensity))
            painter.setBrush(QColor(color.red(), color.green(), color.blue(), min(180, glow_alpha)))
            glow_radius = 3.6 + min(2.0, self._glow_intensity) * .45
            painter.drawEllipse(QPointF(6, 6), glow_radius, glow_radius)
        painter.setBrush(color)
        scale = (.78, .88, 1.0, 1.1, 1.2)[size_bin]
        dot_size = max(.8, self._particle_size * scale)
        painter.drawEllipse(QPointF(6, 6), dot_size, dot_size)
        painter.end()
        self._sprite_cache[key] = pix
        return pix

    def _sprite_table(self, color_bin=0, size_bin=2):
        # Cached by transitioned palette/size buckets; no sprite or gradient creation per dot.
        key = (color_bin, size_bin)
        table = self._sprite_cache.get(("table", key))
        if table is None:
            table = tuple(tuple(self._sprite(depth, glow, color_bin, size_bin) for glow in (False, True))
                          for depth in range(8))
            self._sprite_cache[("table", key)] = table
        return table

    @staticmethod
    def _average_ms(samples) -> float:
        return sum(samples) / len(samples) * 1000 if samples else 0.0

    @staticmethod
    def _p95_ms(samples) -> float:
        if not samples:
            return 0.0
        ordered = sorted(samples)
        return ordered[min(len(ordered) - 1, int((len(ordered) - 1) * .95))] * 1000

    def render_diagnostics(self):
        times = list(self._frame_times)
        intervals = list(self._frame_intervals)
        stamps = list(self._paint_stamps)
        paint_avg = self._average_ms(times)
        paint_p95 = self._p95_ms(times)
        interval_avg = self._average_ms(intervals)
        interval_p95 = self._p95_ms(intervals)
        paint_hz = (len(stamps) - 1) / (stamps[-1] - stamps[0]) if len(stamps) > 1 and stamps[-1] > stamps[0] else 0.0
        configured_fps = self._configured_fps
        deadline_ms = 1000 / configured_fps if configured_fps > 0 else 0.0
        missed_threshold_ms = deadline_ms * self.MISSED_FRAME_TOLERANCE
        missed = sum(1 for interval in intervals if interval * 1000 > missed_threshold_ms)
        missed_pct = missed / len(intervals) * 100 if intervals else 0.0
        return {
            "configured_fps": configured_fps,
            "paint_event_hz": paint_hz,
            "actual_fps": paint_hz,  # Legacy key: this is paint-event frequency, not displayed FPS.
            "average_frame_interval_ms": interval_avg,
            "p95_frame_interval_ms": interval_p95,
            "average_paint_ms": paint_avg,
            "p95_paint_ms": paint_p95,
            "average_ms": paint_avg,
            "p95_ms": paint_p95,
            "missed_deadlines": missed,
            "missed_deadline_percent": missed_pct,
            "missed_deadline_threshold_ms": missed_threshold_ms,
            "frame_interval_samples": len(intervals),
            "paint_samples": len(times),
            "sample_capacity": self._frame_intervals.maxlen,
            "active_dots": len(self._dot_grid),
        }

    def paintEvent(self, event):  # noqa: N802
        frame_start = time.perf_counter()
        if self._last_paint_start is not None:
            interval = frame_start - self._last_paint_start
            if interval > 0:
                self._frame_intervals.append(interval)
        self._last_paint_start = frame_start
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        width, height = self.width(), self.height()
        cx, cy = width * .5, height * .39
        radius = self.core_radius(width, height)
        c1, _ = self._accent_colors()
        audio_reactivity = min(1.0, self._audio_smoothed * self._audio_intensity) if self._state in ("listening", "recording") else 0.0
        breathing = 1 + self._visual["breathing"] * math.sin(self._phase) + audio_reactivity * (.025 if not self._reduced_motion else .008)
        wave_offset = int(self._phase * 40) & 255
        color_bin = max(0, min(7, round(self._visual["red_mix"] * 7)))
        size_bin = max(0, min(4, round((self._visual["dot_scale"] - .78) / .105)))
        table = self._sprite_table(color_bin, size_bin)
        pulse = .5 + .5 * self._wave_table[wave_offset]
        for index, (x, y, radial) in enumerate(self._dot_grid):
            wave_value = 0.0
            for pattern, weight in self._active_patterns:
                phase_index = (wave_offset + self._wave_phases[pattern][index]) & 255
                value = self._wave_table[phase_index]
                if pattern == "intersect":
                    cross = self._wave_table[(wave_offset + int((y+1)*127.5)) & 255]
                    value = (value + cross) * .5
                elif pattern == "pulse":
                    value = self._wave_table[wave_offset]
                wave_value += value * weight
            wave = .5 + (self._visual["wave_intensity"] + audio_reactivity * .45) * wave_value * .5
            depth = max(0.0, 1.0 - radial)
            brightness = self._visual["brightness"] + depth * .19 + max(0.0, wave) * .39 + audio_reactivity * .20
            # STARTUP's center-first illumination remains circular and all dots retain a visible floor.
            if self._state == "startup":
                front = min(1.0, self._phase * .20)
                brightness *= .28 + .72 * max(0.0, min(1.0, (front - radial) * 4 + .35))
            if self._state == "offline":
                brightness *= .65 + .20 * pulse
            if self._state in ("standby", "speaking"):
                brightness += pulse * (.08 if self._state == "standby" else .22)
            brightness = max(.13, min(1.0, brightness))
            brightness_bin = max(0, min(7, int(brightness * 7)))
            sprite = table[brightness_bin][int(self._particle_glow and brightness > .53)]
            px = cx + x * radius * breathing
            py = cy + y * radius * breathing
            painter.drawPixmap(QPointF(px-6, py-6), sprite)
        label = self.STATE_LABELS.get(self._state, self._state.upper())
        painter.setFont(self._label_font)
        painter.setPen(c1)
        painter.drawText(QRectF(0, height-42, width, 18), Qt.AlignCenter, label)
        painter.setFont(self._activity_font)
        painter.setPen(self._text_muted_color)
        activity_key = (self._subtitle, width)
        if activity_key != self._activity_cache_key:
            self._activity_cache_key = activity_key
            self._activity_cache_text = self._activity_metrics.elidedText(
                self._subtitle, Qt.ElideRight, max(24, width-24))
        painter.drawText(QRectF(12, height-22, width-24, 16), Qt.AlignCenter, self._activity_cache_text)
        painter.end()
        ended = time.perf_counter()
        self._frame_times.append(ended-frame_start)
        self._paint_stamps.append(ended)

    def hideEvent(self, event):
        self._timer.stop()
        self._last_paint_start = None
        super().hideEvent(event)

    def showEvent(self, event):
        self._last_ms = self._elapsed.elapsed()
        self._last_paint_start = None
        if not self.isMinimized() and not self._timer.isActive():
            self._timer.start()
        super().showEvent(event)

    def changeEvent(self, event):
        if event.type() == QEvent.WindowStateChange:
            if self.isMinimized():
                self._timer.stop()
                self._last_paint_start = None
            elif self.isVisible():
                self._last_ms = self._elapsed.elapsed()
                self._last_paint_start = None
                self._timer.start()
        super().changeEvent(event)
