import math

from aster_ai.performance import PerformanceDiagnostics, thermal_pressure, PressureHysteresis


def test_diagnostics_marks_missing_measurements_unavailable():
    text = PerformanceDiagnostics().render()
    assert "Time to first token: Unavailable" in text
    assert "VRAM: Unavailable" in text


def test_thermal_pressure_only_when_measured_sensor_crosses_threshold():
    assert thermal_pressure({"CPU": None, "GPU": None}, 85) is False
    assert thermal_pressure({"CPU": 86.0, "GPU": None}, 85) is True
    assert thermal_pressure({"CPU": 70.0, "GPU": 80.0}, 85) is False


def test_animation_pressure_hysteresis_recovers_after_clear_samples():
    state = PressureHysteresis(clear_samples=3)
    assert state.update(True) is True
    assert state.update(False) is True
    assert state.update(False) is True
    assert state.update(False) is False


def test_benchmark_worker_has_cancellation_event_and_profile_choices_are_bounded():
    from aster_ai.ui.dialogs import _BenchmarkWorker
    from aster_ai.config import performance_limits
    worker = _BenchmarkWorker(None, "model", ["eco", "balanced"])
    assert worker.cancel_event.is_set() is False
    assert performance_limits("eco", 8192)["context"] < performance_limits("balanced", 8192)["context"]


def test_particle_core_settings_support_30_and_60_fps():
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from aster_ai.ui.core_widget import AICoreWidget
    from aster_ai.ui.theme import get_theme
    widget=AICoreWidget(get_theme("jarvis"))
    widget.set_particle_settings(600, 3.0, True, 30.0, 60)
    assert widget._particle_count == 512
    assert widget._timer.interval() in (16,17)
    widget.set_refresh_rate(30)
    assert widget._timer.interval() == 33
    widget.close()


def test_cartesian_dot_grid_has_full_circle_coverage_and_even_spacing():
    from aster_ai.ui.core_widget import AICoreWidget
    pts=AICoreWidget._make_dot_grid(320)
    assert len(pts)>250
    assert all(x*x+y*y <= 1.000001 for x,y,_ in pts)
    assert min(x for x,_,_ in pts)<-.89 and max(x for x,_,_ in pts)>.89
    assert min(y for _,y,_ in pts)<-.89 and max(y for _,y,_ in pts)>.89


def test_dot_matrix_positions_remain_fixed_and_inside_circle_over_wave_phase():
    from aster_ai.ui.core_widget import AICoreWidget
    points=AICoreWidget._make_dot_grid(180)
    original=tuple((x,y) for x,y,_ in points)
    for phase in [i*.31 for i in range(24)]:
        # Wave phase changes luminance only; geometric positions must not move.
        assert tuple((x,y) for x,y,_ in points)==original
        assert all(x*x+y*y<=1.000001 for x,y,_ in points)


def test_hidden_widget_suspends_timer():
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from aster_ai.ui.core_widget import AICoreWidget
    from aster_ai.ui.theme import get_theme
    app=QApplication.instance() or QApplication([]); w=AICoreWidget(get_theme("jarvis")); w.show(); app.processEvents()
    assert w._timer.isActive(); w.hide(); app.processEvents(); assert not w._timer.isActive(); w.close()


def test_core_sphere_scales_with_sidebar_widget_size():
    from aster_ai.ui.core_widget import AICoreWidget
    small=AICoreWidget.core_radius(216,210); large=AICoreWidget.core_radius(300,236)
    assert 0 < small < large
    assert large <= 300*.425


def test_animation_delta_is_clamped_and_status_text_is_retained():
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from aster_ai.ui.core_widget import AICoreWidget
    from aster_ai.ui.theme import get_theme
    app=QApplication.instance() or QApplication([]); w=AICoreWidget(get_theme("jarvis"))
    assert w.clamp_frame_delta(10.0) <= .10
    assert w.clamp_frame_delta(-1.0) == 0
    w.set_state("transcribing", "Loading Whisper model")
    assert w._state == "transcribing" and w._subtitle == "Loading Whisper model"
    w.set_refresh_rate(5)
    assert w.render_diagnostics()["configured_fps"] == 5
    w.close()


def test_state_activity_drives_smooth_motion_profile_changes():
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from aster_ai.ui.core_widget import AICoreWidget
    from aster_ai.ui.theme import get_theme
    app=QApplication.instance() or QApplication([]); w=AICoreWidget(get_theme("jarvis"))
    idle_speed=w._motion_target["wave_speed"]
    w.set_state("streaming", "Streaming response")
    assert w._motion_target["wave_speed"] > idle_speed
    before=w._motion["wave_speed"]; w._advance_motion(.05)
    assert before < w._motion["wave_speed"] < w._motion_target["wave_speed"]
    streaming=w._motion_target["wave_speed"]
    w.set_state("transcribing", "Transcribing microphone audio")
    assert w._motion_target["wave_speed"] < streaming
    before=w._motion["wave_speed"]; w._advance_motion(.05)
    assert w._motion_target["wave_speed"] < w._motion["wave_speed"] < before
    w.close()


def test_render_diagnostics_reports_configured_rate_and_dot_count():
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from aster_ai.ui.core_widget import AICoreWidget
    from aster_ai.ui.theme import get_theme
    app=QApplication.instance() or QApplication([]); widget=AICoreWidget(get_theme("jarvis"))
    widget.set_particle_settings(240,1.5,False,20,60); d=widget.render_diagnostics()
    assert d["configured_fps"]==59 or d["configured_fps"]==60
    assert d["active_dots"]==len(widget._dot_grid) and d["average_ms"]>=0 and d["p95_ms"]>=0
    widget.close()


def test_each_application_state_selects_its_own_matrix_pattern_and_status_label():
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from aster_ai.ui.core_widget import AICoreWidget
    from aster_ai.ui.theme import get_theme
    app=QApplication.instance() or QApplication([]); w=AICoreWidget(get_theme("jarvis"))
    expected={"startup":"radial", "standby":"pulse", "listening":"ring", "recording":"ring",
              "preparing_audio":"scan", "transcribing":"scan",
              "model_loading":"orbit", "processing":"diagonal", "reasoning":"intersect",
              "generating":"flow", "speaking":"pulse", "error":"pulse", "offline":"pulse"}
    for state, pattern in expected.items():
        w.set_state(state, f"{state} activity")
        assert w._state == state
        assert w._visual_target["patterns"][pattern] == 1.0
        assert w.STATE_LABELS[state]
    assert w.STATE_LABELS["thinking"] == "PROCESSING"
    assert w.STATE_LABELS["reasoning"] == "REASONING"
    w.close()


def test_interrupted_state_transition_retargets_from_current_visual_without_jump():
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from aster_ai.ui.core_widget import AICoreWidget
    from aster_ai.ui.theme import get_theme
    app=QApplication.instance() or QApplication([]); w=AICoreWidget(get_theme("jarvis"))
    w.set_state("generating", "Streaming answer")
    w._advance_motion(.12)
    current=w._visual["brightness"]
    w.set_state("error", "Inference failed")
    assert w._transition_start["brightness"] == current
    assert w._visual["brightness"] == current
    w._advance_motion(.05)
    assert w._visual["brightness"] != current
    assert abs(w._visual["brightness"]-current) < abs(w._visual_target["brightness"]-current)
    w.close()


def test_reduced_motion_and_transition_duration_are_configurable_and_bounded():
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from aster_ai.ui.core_widget import AICoreWidget
    from aster_ai.ui.theme import get_theme
    app=QApplication.instance() or QApplication([]); w=AICoreWidget(get_theme("jarvis"))
    w.set_transition_settings(9000, True)
    assert w._transition_duration_ms == 3000 and w._reduced_motion
    w.set_state("generating", "Streaming")
    assert w._visual_target["wave_intensity"] <= .16
    assert w._visual_target["wave_speed"] <= .30
    w.set_transition_settings(0, False)
    assert w._transition_elapsed == 0
    assert w._visual["wave_intensity"] == w._visual_target["wave_intensity"]
    w.close()


def test_config_persists_transition_and_reduced_motion_settings():
    from aster_ai.config import AppConfig
    config=AppConfig(animation_transition_ms=750, animation_reduced_motion=True)
    restored=AppConfig.from_dict(config.to_dict())
    assert restored.animation_transition_ms == 750
    assert restored.animation_reduced_motion is True


def test_audio_amplitude_changes_only_listening_visuals_and_releases_smoothly():
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from aster_ai.ui.core_widget import AICoreWidget
    from aster_ai.ui.theme import get_theme
    app=QApplication.instance() or QApplication([]); w=AICoreWidget(get_theme("jarvis"))
    w.set_transition_settings(0, False)
    w.set_state("recording", "Recording microphone audio")
    w.set_audio_amplitude(.18, .35)
    w._advance_motion(.08)
    active=w.audio_visual_level
    assert active > 0
    w.set_audio_amplitude(0, 0)
    w._advance_motion(.08)
    assert 0 < w.audio_visual_level < active
    w.set_state("processing", "Preparing response")
    assert w.audio_visual_level == 0
    w.set_audio_amplitude(1, 1)
    assert w.audio_visual_level == 0
    w.close()


def test_audio_normalization_noise_floor_sensitivity_and_clipping():
    from aster_ai.ui.core_widget import AICoreWidget
    assert AICoreWidget.normalize_audio_amplitude(0, 0, 100) == 0
    sensitive=AICoreWidget.normalize_audio_amplitude(.04, .06, 100)
    quiet=AICoreWidget.normalize_audio_amplitude(.04, .06, 0)
    clipped=AICoreWidget.normalize_audio_amplitude(1.0, 1.0, 50)
    invalid=AICoreWidget.normalize_audio_amplitude(float("nan"), float("inf"), 50)
    assert sensitive > quiet >= 0
    assert clipped == 1.0
    assert invalid == 0.0


def test_audio_smoothing_and_disable_clear_visual_level():
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from aster_ai.ui.core_widget import AICoreWidget
    from aster_ai.ui.theme import get_theme
    app=QApplication.instance() or QApplication([]); w=AICoreWidget(get_theme("jarvis"))
    w.set_transition_settings(0, False); w.set_audio_reactivity_settings(True, 50, 1, 500)
    w.set_state("listening", "Listening")
    w.set_audio_amplitude(.3, .5); w._advance_motion(.02)
    first=w.audio_visual_level
    w._advance_motion(.02)
    assert w.audio_visual_level > first
    w.set_audio_reactivity_settings(False, 50, 1, 120)
    assert w.audio_visual_level == 0
    w.close()


def test_audio_mailbox_provider_is_not_polled_when_core_is_hidden():
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from aster_ai.ui.core_widget import AICoreWidget
    from aster_ai.ui.theme import get_theme
    app=QApplication.instance() or QApplication([]); w=AICoreWidget(get_theme("jarvis"))
    calls=[]; w.set_audio_input_provider(lambda: (calls.append(1) or .2, .4))
    w.set_state("recording", "Recording")
    w.show(); app.processEvents(); w._tick()
    assert calls
    w.hide(); app.processEvents(); calls.clear(); w._tick()
    assert calls == []
    w.close()


def test_theme_switch_during_active_animation_preserves_state_and_audio_level():
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from aster_ai.ui.core_widget import AICoreWidget
    from aster_ai.ui.theme import get_theme
    app=QApplication.instance() or QApplication([]); w=AICoreWidget(get_theme("jarvis"))
    w.set_transition_settings(0, False); w.set_state("recording", "Recording")
    w.set_audio_amplitude(.2, .4); w._advance_motion(.08)
    level=w.audio_visual_level
    w.set_theme(get_theme("matrix"))
    assert w._theme.key == "matrix" and w._state == "recording"
    assert w.audio_visual_level == level
    assert not w._sprite_cache
    w.close()


def test_rendering_diagnostics_use_bounded_buffers_and_measure_intervals_paint_and_deadlines():
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from aster_ai.ui.core_widget import AICoreWidget
    from aster_ai.ui.theme import get_theme
    from PySide6.QtCore import Qt
    app = QApplication.instance() or QApplication([])
    w = AICoreWidget(get_theme("jarvis"))
    assert w._timer.timerType() == Qt.PreciseTimer
    w.set_refresh_rate(30)
    w._frame_intervals.extend([.033] * 100 + [.050] * 30)
    w._frame_times.extend([.001] * 100 + [.003] * 30)
    w._paint_stamps.extend(i * .033 for i in range(200))
    d = w.render_diagnostics()
    assert d["configured_fps"] == 30
    assert d["sample_capacity"] == 120
    assert len(w._frame_intervals) == 120 and len(w._frame_times) == 120 and len(w._paint_stamps) == 120
    assert d["frame_interval_samples"] == 120
    assert abs(d["average_frame_interval_ms"] - 37.25) < 1e-6
    assert abs(d["p95_frame_interval_ms"] - 50.0) < 1e-6
    assert abs(d["average_paint_ms"] - 1.5) < 1e-6
    assert abs(d["p95_paint_ms"] - 3.0) < 1e-6
    assert abs(d["average_ms"] - d["average_paint_ms"]) < 1e-9
    assert d["missed_deadlines"] == 30
    assert d["paint_event_hz"] > 0

    w.set_refresh_rate(60)
    assert w.render_diagnostics()["configured_fps"] == 60
    w._frame_intervals.extend([.017] * 100 + [.025] * 20)
    d60 = w.render_diagnostics()
    assert len(w._frame_intervals) == 120
    assert d60["missed_deadlines"] == 20
    w.close()


def test_performance_diagnostics_reports_application_cpu_and_ram_measurements():
    diagnostics = PerformanceDiagnostics()
    assert "Application CPU: Unavailable" in diagnostics.render()
    assert "Application RAM: Unavailable" in diagnostics.render()
    diagnostics.update(app_cpu_percent=3.5, app_ram_mb=123.4)
    text = diagnostics.render()
    assert "Application CPU: 3.50 % (measured)" in text
    assert "Application RAM: 123.40 MB (measured)" in text


def test_monitor_samples_application_process_cpu_and_ram_and_handles_unavailable_process():
    import psutil
    from aster_ai.monitor import HardwareMonitor, HardwareStats
    monitor = HardwareMonitor.__new__(HardwareMonitor)
    monitor._process = psutil.Process()
    monitor._process.cpu_percent(interval=None)
    cpu, ram_mb = monitor._sample_process()
    assert cpu is not None and cpu >= 0.0
    assert ram_mb is not None and ram_mb > 0.0
    monitor._process = None
    assert monitor._sample_process() == (None, None)
    stats = HardwareStats()
    assert stats.app_cpu_percent is None and stats.app_ram_mb is None


def test_performance_tab_renders_rendering_metrics_without_claiming_displayed_fps():
    from types import SimpleNamespace
    from aster_ai.ui.dialogs import SettingsDialog

    class _Text:
        text = ""
        def setPlainText(self, text):
            self.text = text

    metrics = {
        "configured_fps": 60,
        "paint_event_hz": 58.2,
        "actual_fps": 58.2,
        "average_frame_interval_ms": 17.2,
        "p95_frame_interval_ms": 19.8,
        "average_paint_ms": 0.51,
        "p95_paint_ms": 0.73,
        "average_ms": 0.51,
        "p95_ms": 0.73,
        "missed_deadlines": 3,
        "missed_deadline_percent": 2.5,
        "missed_deadline_threshold_ms": 19.5,
        "frame_interval_samples": 120,
        "paint_samples": 120,
        "active_dots": 180,
    }

    class _Harness:
        _refresh_performance = SettingsDialog._refresh_performance
        def __init__(self):
            self.core_widget = SimpleNamespace(render_diagnostics=lambda: metrics)
            self.monitor = SimpleNamespace(snapshot=lambda: SimpleNamespace(
                app_cpu_percent=4.2, app_ram_mb=210.5))
            self.txt_performance = _Text()
        def parent(self):
            return self

    harness = _Harness()
    harness._refresh_performance()
    text = harness.txt_performance.text
    assert "Paint-event frequency: 58.2 Hz" in text
    assert "not displayed/compositor FPS" in text
    assert "Average frame interval: 17.20 ms" in text
    assert "95th percentile frame interval: 19.80 ms" in text
    assert "Average paint duration: 0.51 ms" in text
    assert "95th percentile paint duration: 0.73 ms" in text
    assert "Missed frame deadlines: 3 / 120" in text
    assert "Application CPU: 4.20 % (measured)" in text
    assert "Application RAM: 210.50 MB (measured)" in text
    assert "Actual FPS:" not in text


def test_core_timer_does_not_start_until_shown_and_suspends_hidden_or_minimized():
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from aster_ai.ui.core_widget import AICoreWidget
    from aster_ai.ui.theme import get_theme
    app = QApplication.instance() or QApplication([])
    w = AICoreWidget(get_theme("jarvis"))
    assert not w._timer.isActive()
    w.show(); app.processEvents()
    assert w._timer.isActive()
    w.showMinimized(); app.processEvents()
    assert w.isMinimized() and not w._timer.isActive()
    w.showNormal(); app.processEvents()
    assert w._timer.isActive()
    w.hide(); app.processEvents()
    assert not w._timer.isActive()
    w.close()


def test_core_noop_setters_do_not_invalidate_caches_or_rebuild_grid():
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from aster_ai.ui.core_widget import AICoreWidget
    from aster_ai.ui.theme import get_theme
    app = QApplication.instance() or QApplication([])
    w = AICoreWidget(get_theme("jarvis"))
    grid = w._dot_grid
    w._sprite_cache["sentinel"] = object()
    w.set_particle_settings(180, 2.0, True, 24.0, 30)
    w.set_theme(get_theme("jarvis"))
    assert w._dot_grid is grid
    assert "sentinel" in w._sprite_cache
    w.set_theme(get_theme("matrix"))
    assert not w._sprite_cache
    w.close()


def test_telemetry_widget_skips_redundant_text_value_and_repeated_stylesheet_updates():
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from aster_ai.monitor import HardwareStats
    from aster_ai.ui.telemetry_widget import TelemetryWidget
    from aster_ai.ui.theme import get_theme
    app = QApplication.instance() or QApplication([])
    widget = TelemetryWidget(get_theme("jarvis"))
    style_calls = []
    original = widget.cpu_row.bar.setStyleSheet
    widget.cpu_row.bar.setStyleSheet = lambda sheet: (style_calls.append(sheet), original(sheet))
    stats = HardwareStats(cpu_percent=10.0, ram_used_gb=4.0, ram_total_gb=8.0,
                          ram_percent=50.0, cpu_name="CPU", gpu_name="GPU", gpu_status="live")
    widget.update_stats(stats)
    widget.update_stats(stats)
    assert len(style_calls) == 1
    widget.update_stats(HardwareStats(cpu_percent=11.0, ram_used_gb=4.0, ram_total_gb=8.0,
                                      ram_percent=50.0, cpu_name="CPU", gpu_name="GPU", gpu_status="live"))
    assert len(style_calls) == 1
    widget.set_theme(get_theme("matrix"))
    widget.update_stats(stats)
    assert len(style_calls) == 2
    widget.close()


def test_main_window_telemetry_pauses_when_hidden_or_minimized_and_skips_hidden_widget(monkeypatch):
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from types import SimpleNamespace
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication, QMainWindow
    from aster_ai.monitor import HardwareStats
    from aster_ai.ui import main_window as main_window_module
    from aster_ai.ui.main_window import AsterMainWindow
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(main_window_module, "temperature_readings", lambda: {"CPU": None, "GPU": None})

    class _Monitor:
        def __init__(self):
            self.pause_calls = []
        def set_paused(self, paused):
            self.pause_calls.append(paused)
        def snapshot(self):
            return HardwareStats(ram_used_gb=1.0, ram_total_gb=8.0, ram_percent=12.5,
                                 cpu_name="CPU", gpu_name="GPU", gpu_status="live")

    class _Telemetry:
        def __init__(self):
            self.visible = True
            self.calls = 0
        def isVisible(self):
            return self.visible
        def update_stats(self, _stats):
            self.calls += 1

    class _Harness(AsterMainWindow):
        showEvent = AsterMainWindow.showEvent
        hideEvent = AsterMainWindow.hideEvent
        changeEvent = AsterMainWindow.changeEvent
        _set_telemetry_active = AsterMainWindow._set_telemetry_active
        _refresh_telemetry = AsterMainWindow._refresh_telemetry
        def __init__(self):
            QMainWindow.__init__(self)
            self.config = SimpleNamespace(ram_headroom_gb=2.0, thermal_warning_c=85, animation_fps=30)
            self.monitor = _Monitor()
            self.telemetry = _Telemetry()
            self._telemetry_timer = QTimer(self)
            self._telemetry_timer.setInterval(1000)
            self._animation_pressure = PressureHysteresis(clear_samples=5)
            self.core_rates = []
            self.core_widget = SimpleNamespace(set_refresh_rate=lambda hz: self.core_rates.append(hz))

    harness = _Harness()
    assert not harness._telemetry_timer.isActive()
    harness.show(); app.processEvents()
    assert harness._telemetry_timer.isActive()
    # Hardware monitoring must stay live while hidden/minimized so safety checks
    # and get_system_status never read stale data.
    assert harness.monitor.pause_calls == []
    assert harness.telemetry.calls == 1
    harness.hide(); app.processEvents()
    assert not harness._telemetry_timer.isActive()
    assert harness.monitor.pause_calls == []
    harness.show(); app.processEvents()
    assert harness._telemetry_timer.isActive()
    harness.showMinimized(); app.processEvents()
    assert not harness._telemetry_timer.isActive()
    assert harness.monitor.pause_calls == []
    harness.showNormal(); app.processEvents()
    assert harness._telemetry_timer.isActive()
    assert harness.monitor.pause_calls == []
    before = harness.telemetry.calls
    harness.telemetry.visible = False
    harness._refresh_telemetry()
    assert harness.telemetry.calls == before
    harness.hide()
    app.processEvents()
    harness.deleteLater()
    app.processEvents()
