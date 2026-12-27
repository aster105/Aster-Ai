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
from aster_ai.ui.theme import THEMES, build_stylesheet, get_theme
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


def test_animation_transition_controls_persist(app, mocked_voice_devices):
    dialog = SettingsDialog(AppConfig(), _models(), mocked_voice_devices, get_theme("jarvis"))
    dialog.sp_transition.setValue(850)
    dialog.chk_reduced_motion.setChecked(True)
    dialog._on_save()
    result = dialog.result_config()
    assert result.animation_transition_ms == 850
    assert result.animation_reduced_motion is True
    dialog.chk_audio_reactivity.setChecked(False)
    dialog.sp_mic_sensitivity.setValue(72)
    dialog.sp_audio_intensity.setValue(1.4)
    dialog.sp_audio_smoothing.setValue(240)
    dialog._on_save()
    result=dialog.result_config()
    assert result.audio_reactivity_enabled is False
    assert result.microphone_sensitivity == 72
    assert result.audio_animation_intensity == pytest.approx(1.4)
    assert result.audio_smoothing_ms == 240
    dialog.deleteLater()
    app.processEvents()


def test_appearance_preview_switch_custom_accent_and_reset(app, mocked_voice_devices):
    dialog=SettingsDialog(AppConfig(theme="bad-theme"), _models(), mocked_voice_devices, get_theme("jarvis"))
    assert dialog.cb_appearance_theme.currentData() == "jarvis"
    dialog.cb_appearance_theme.setCurrentIndex(dialog.cb_appearance_theme.findData("matrix"))
    assert dialog._appearance_preview_theme.key == "matrix"
    dialog.ed_custom_accent.setText("#B34DFF")
    assert dialog._appearance_preview_theme.accent_rgb == (179, 77, 255)
    dialog.sp_core_glow.setValue(1.7)
    dialog.sp_corner_radius.setValue(16)
    assert "border-radius: 16px" in dialog.styleSheet()
    dialog._reset_appearance()
    assert dialog.cb_appearance_theme.currentData() == "jarvis"
    assert dialog.ed_custom_accent.text() == ""
    assert dialog.sp_core_glow.value() == pytest.approx(1.0)
    assert dialog.sp_corner_radius.value() == 10
    dialog.deleteLater(); app.processEvents()


def test_appearance_preferences_persist_across_storage_restart(app, mocked_voice_devices, tmp_path):
    dialog=SettingsDialog(AppConfig(), _models(), mocked_voice_devices, get_theme("jarvis"))
    dialog.cb_appearance_theme.setCurrentIndex(dialog.cb_appearance_theme.findData("aster"))
    dialog.ed_custom_accent.setText("#4AB3E8")
    dialog.sp_core_glow.setValue(1.6)
    dialog.sp_corner_radius.setValue(14)
    dialog._on_save()
    storage=Storage(tmp_path / "appearance.db")
    try:
        storage.save_config(dialog.result_config())
        restored=storage.load_config()
        assert restored.theme == "aster"
        assert restored.custom_accent_color == "#4AB3E8"
        assert restored.core_glow_intensity == pytest.approx(1.6)
        assert restored.interface_corner_radius == 14
    finally:
        storage.close(); dialog.deleteLater(); app.processEvents()


def test_all_builtin_theme_palettes_and_invalid_fallback():
    assert set(THEMES) == {"aster", "jarvis", "ultron", "matrix"}
    for key, palette in THEMES.items():
        assert get_theme(key) is palette
        stylesheet=build_stylesheet(palette, 13)
        assert f"background-color: {palette.bg_root}" in stylesheet
        assert f"border-radius: 13px" in stylesheet
        assert f"background-color: {palette.danger_bg}" in stylesheet
        assert palette.warn != palette.danger
        assert palette.text_on_accent in ("#FFFFFF", "#000000")
    assert get_theme("not-a-theme").key == "jarvis"
    assert get_theme("matrix", "#GGGGGG").accent == THEMES["matrix"].accent
    assert get_theme("matrix", "#abcdef").accent_rgb == (171, 205, 239)
    assert get_theme("matrix", "#FFFFFF").text_on_accent == "#000000"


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
