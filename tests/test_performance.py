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
