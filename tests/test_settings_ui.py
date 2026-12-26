from __future__ import annotations

import os
import logging
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication, QComboBox
from PySide6.QtWidgets import QMessageBox

from aster_ai.config import AppConfig
from aster_ai.llm_client import ModelInfo
from aster_ai.storage import Storage
from aster_ai.ui.dialogs import SettingsDialog
from aster_ai.ui.main_window import AsterMainWindow
from aster_ai.ui.theme import get_theme
from aster_ai.voice import VoiceCapabilities, VoiceEngine


@pytest.fixture(scope="module")
def app():
    instance = QApplication.instance() or QApplication([])
    yield instance


@pytest.fixture
def mocked_voice_devices(monkeypatch):
    monkeypatch.setattr(VoiceEngine, "list_input_devices", staticmethod(lambda: []))
    monkeypatch.setattr(VoiceEngine, "input_device_details", staticmethod(lambda _name=None: {
        "device_name": "Mock microphone", "device_id": 0, "sample_rate": 16000, "channels": 1
    }))
    return VoiceEngine()


def _models():
    return [
        ModelInfo("model-a", "Model A", "llm", reasoning_options=["off", "low", "high"], reasoning_default="low"),
        ModelInfo("model-b", "Model B", "llm", reasoning_options=["on"], reasoning_default="on"),
        ModelInfo("plain", "Plain model", "llm"),
    ]


def test_settings_dialog_constructs_and_opens(app, mocked_voice_devices):
    dialog = SettingsDialog(AppConfig(), _models(), mocked_voice_devices, get_theme("jarvis"))
    assert dialog._diag_watchdog is not None
    dialog.show()
    app.processEvents()
    assert dialog.isVisible()
    dialog.close()
    dialog.deleteLater()
    app.processEvents()


def test_settings_voice_reasoning_options_change_and_persist(app, mocked_voice_devices, tmp_path):
    config = AppConfig(reasoning_text_preferences={"model-a": "high"})
    dialog = SettingsDialog(config, _models(), mocked_voice_devices, get_theme("jarvis"))
    assert [dialog.cb_voice_reasoning.itemData(i) for i in range(dialog.cb_voice_reasoning.count())] == [
        "auto", "off", "low", "high"
    ]
    dialog.cb_voice_reasoning.setCurrentIndex(dialog.cb_voice_reasoning.findData("high"))
    dialog.cb_voice_reasoning_model.setCurrentIndex(dialog.cb_voice_reasoning_model.findData("model-b"))
    assert [dialog.cb_voice_reasoning.itemData(i) for i in range(dialog.cb_voice_reasoning.count())] == ["auto", "on"]
    dialog.cb_voice_reasoning.setCurrentIndex(dialog.cb_voice_reasoning.findData("on"))
    dialog._on_save()
    updated = dialog.result_config()
    assert updated.reasoning_voice_preferences["model-a"] == "high"
    assert updated.reasoning_voice_preferences["model-b"] == "on"

    storage = Storage(tmp_path / "settings.db")
    try:
        storage.save_config(updated)
        restarted_config = storage.load_config()
        assert restarted_config.reasoning_text_preferences == {"model-a": "high"}
        assert restarted_config.reasoning_voice_preferences == {"model-a": "high", "model-b": "on"}
    finally:
        storage.close()
    dialog.deleteLater()
    app.processEvents()


def test_text_reasoning_selector_updates_and_saves_per_model(app, tmp_path):
    class Harness:
        _set_reasoning_model = AsterMainWindow._set_reasoning_model
        _on_reasoning_preference_changed = AsterMainWindow._on_reasoning_preference_changed

        def _reasoning_model_id(self):
            return "model-a"

    config = AppConfig()
    storage = Storage(tmp_path / "text-reasoning.db")
    try:
        harness = Harness()
        harness.config = config
        harness._models = _models()
        harness.cb_reasoning_text = QComboBox()
        harness.storage = storage
        harness._set_reasoning_model("model-a")
        assert [harness.cb_reasoning_text.itemData(i) for i in range(harness.cb_reasoning_text.count())] == [
            "auto", "off", "low", "high"
        ]
        harness.cb_reasoning_text.setCurrentIndex(harness.cb_reasoning_text.findData("high"))
        harness._on_reasoning_preference_changed(0)
        assert storage.load_config().reasoning_text_preferences["model-a"] == "high"
        harness._set_reasoning_model("plain")
        assert harness.cb_reasoning_text.isEnabled() is False
        assert harness.cb_reasoning_text.count() == 1
    finally:
        storage.close()


def test_settings_failure_shows_error_and_diagnostic_log_omits_exception_text(monkeypatch, caplog):
    class Harness:
        _log_ui_exception = staticmethod(AsterMainWindow._log_ui_exception)

        def _show_settings_dialog(self):
            raise RuntimeError("private conversation text must not reach the log")

    notices = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: notices.append(args))
    with caplog.at_level(logging.ERROR, logger="aster_ai.ui.main_window"):
        AsterMainWindow.open_settings(Harness())
    assert notices and "RuntimeError: private conversation text" in notices[0][-1]
    assert "Settings dialog failed (RuntimeError)" in caplog.text
    assert "private conversation text" not in caplog.text


def test_microphone_and_speaker_controls_operate_independently():
    class Button:
        def __init__(self):
            self.text = ""
            self.tooltip = ""
            self.enabled = True

        def setText(self, text):
            self.text = text

        def setToolTip(self, text):
            self.tooltip = text

        def setEnabled(self, enabled):
            self.enabled = enabled

    class Voice:
        capabilities = VoiceCapabilities(True, "SAPI", True, "test", "ready")

        def __init__(self):
            self.started = None
            self.stopped = 0
            self.cancelled = 0
            self.spoken_stop = 0

        def record_and_transcribe_async(self, **kwargs):
            self.started = kwargs

        def stop_listening(self):
            self.stopped += 1

        def cancel_voice_operation(self):
            self.cancelled += 1

        def stop_speaking(self):
            self.spoken_stop += 1

    class StorageStub:
        def save_config(self, _config):
            pass

    class Core:
        def set_state(self, *_args):
            pass

    voice = Voice()
    button = Button()
    config = AppConfig()
    ui = SimpleNamespace(
        _voice_phase="idle", _listening=False, voice=voice, config=config,
        btn_mic=button, core_widget=Core(), storage=StorageStub(),
        _voice_events=SimpleNamespace(stt_level=SimpleNamespace(emit=lambda *_: None),
                                      stt_result=SimpleNamespace(emit=lambda *_: None),
                                      stt_error=SimpleNamespace(emit=lambda *_: None),
                                      stt_stage=SimpleNamespace(emit=lambda *_: None),
                                      stt_metrics=SimpleNamespace(emit=lambda *_: None),
                                      stt_terminal=SimpleNamespace(emit=lambda *_: None)),
    )
    AsterMainWindow._toggle_mic(ui)
    assert ui._voice_phase == "recording" and voice.started is not None
    AsterMainWindow._toggle_mic(ui)
    assert voice.stopped == 1 and ui._voice_phase == "processing"
    AsterMainWindow._toggle_mic(ui)
    assert voice.cancelled == 1 and button.enabled is False

    speaker = Button()
    speaker_ui = SimpleNamespace(config=AppConfig(tts_enabled=False), storage=StorageStub(),
                                 btn_tts=speaker, voice=voice)
    AsterMainWindow._toggle_tts(speaker_ui)
    assert speaker_ui.config.tts_enabled is True and speaker.text == "🔊"
    AsterMainWindow._toggle_tts(speaker_ui)
    assert speaker_ui.config.tts_enabled is False and speaker.text == "🔈"
    assert voice.spoken_stop == 1
