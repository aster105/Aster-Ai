from __future__ import annotations

import os
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import (
    QApplication, QComboBox, QFrame, QLabel, QMainWindow, QPlainTextEdit,
    QPushButton, QStackedWidget, QVBoxLayout, QWidget,
)

from aster_ai.config import AppConfig
from aster_ai.storage import Storage
from aster_ai.ui.core_widget import AICoreWidget
from aster_ai.ui.main_window import AsterMainWindow
from aster_ai.ui.theme import get_theme


def _app():
    return QApplication.instance() or QApplication([])


class _Storage:
    def __init__(self):
        self.saved = 0

    def save_config(self, _config):
        self.saved += 1

    def get_messages(self, _conversation_id):
        return []


class _ModeHarness(QMainWindow):
    _set_interface_mode = AsterMainWindow._set_interface_mode
    _move_core_to_immersive = AsterMainWindow._move_core_to_immersive
    _move_core_to_sidebar = AsterMainWindow._move_core_to_sidebar
    _move_dock_to_immersive = AsterMainWindow._move_dock_to_immersive
    _move_dock_to_center = AsterMainWindow._move_dock_to_center
    _move_telemetry_to_immersive = AsterMainWindow._move_telemetry_to_immersive
    _move_telemetry_to_inspector = AsterMainWindow._move_telemetry_to_inspector
    _set_immersive_prompt = AsterMainWindow._set_immersive_prompt
    _sync_immersive_snapshot = AsterMainWindow._sync_immersive_snapshot
    toggle_fullscreen = AsterMainWindow.toggle_fullscreen
    exit_fullscreen_or_immersive = AsterMainWindow.exit_fullscreen_or_immersive

    def __init__(self):
        _app()
        super().__init__()
        self.config = SimpleNamespace(interface_mode="standard", immersive_telemetry_expanded=False)
        self.storage = _Storage()
        self._current_conv_id = None
        self._interface_mode = "standard"
        self._pre_immersive_mode = "standard"

        root = QWidget(self)
        self.setCentralWidget(root)
        root_layout = QVBoxLayout(root)
        self.cb_interface_mode = QComboBox()
        for label, value in (("Standard", "standard"), ("Compact", "compact"), ("Immersive", "immersive")):
            self.cb_interface_mode.addItem(label, value)
        self.btn_header_refresh = QPushButton(root)
        self.btn_header_memory = QPushButton(root)
        self.lbl_route_pill = QLabel(root)
        root_layout.addWidget(self.cb_interface_mode)

        self.content_stack = QStackedWidget(root)
        self.standard_page = QWidget(self.content_stack)
        self.standard_layout = QVBoxLayout(self.standard_page)
        self.sidebar_panel = QFrame(self.standard_page)
        self.sidebar_layout = QVBoxLayout(self.sidebar_panel)
        self.center_stage = QFrame(self.standard_page)
        self.center_layout = QVBoxLayout(self.center_stage)
        self.inspector_panel = QFrame(self.standard_page)
        self.inspector_layout = QVBoxLayout(self.inspector_panel)
        for widget in (self.sidebar_panel, self.center_stage, self.inspector_panel):
            self.standard_layout.addWidget(widget)
        self.core_widget = AICoreWidget(get_theme("aster"), self.sidebar_panel)
        self.sidebar_layout.addWidget(self.core_widget)
        self.dock_wrap = QFrame(self.center_stage)
        self.center_layout.addWidget(self.dock_wrap)
        self.telemetry = QFrame(self.inspector_panel)
        self.inspector_layout.addWidget(self.telemetry)

        self.immersive_page = QFrame(self.content_stack)
        self.immersive_layout = QVBoxLayout(self.immersive_page)
        self.lbl_immersive_activity = QLabel(self.immersive_page)
        self.lbl_immersive_transcript = QLabel("Latest input: No prompt yet", self.immersive_page)
        self.txt_immersive_response = QPlainTextEdit(self.immersive_page)
        self.immersive_core_slot = QWidget(self.immersive_page)
        self.immersive_core_layout = QVBoxLayout(self.immersive_core_slot)
        self.immersive_telemetry_panel = QFrame(self.immersive_page)
        self.immersive_telemetry_layout = QVBoxLayout(self.immersive_telemetry_panel)
        self.btn_immersive_telemetry = QPushButton(self.immersive_page)
        self.sidebar_panel.setFixedWidth(240)
        self.immersive_layout.addWidget(self.lbl_immersive_activity)
        self.immersive_layout.addWidget(self.immersive_core_slot)
        self.immersive_layout.addWidget(self.lbl_immersive_transcript)
        self.immersive_layout.addWidget(self.txt_immersive_response)
        self.immersive_layout.addWidget(self.immersive_telemetry_panel)
        self.content_stack.addWidget(self.standard_page)
        self.content_stack.addWidget(self.immersive_page)
        root_layout.addWidget(self.content_stack)


def test_standard_compact_and_immersive_modes_reuse_widgets_and_restore():
    h = _ModeHarness()
    core, dock, telemetry = h.core_widget, h.dock_wrap, h.telemetry
    core.set_state("generating", "Receiving response")
    h._set_interface_mode("immersive", persist=False)
    assert h.content_stack.currentWidget() is h.immersive_page
    assert h.core_widget is core and core.parentWidget() is h.immersive_core_slot
    assert h.dock_wrap is dock and dock.parentWidget() is h.immersive_page
    assert h.telemetry is telemetry and telemetry.parentWidget() is h.inspector_panel
    assert core._state == "generating"

    h.config.immersive_telemetry_expanded = True
    h._set_interface_mode("immersive", persist=False)
    assert telemetry.parentWidget() is h.immersive_telemetry_panel
    h._set_interface_mode("compact", persist=False)
    assert h.content_stack.currentWidget() is h.standard_page
    assert h.sidebar_panel.width() == 184
    assert h.inspector_panel.isHidden()
    assert core.parentWidget() is h.sidebar_panel and dock.parentWidget() is h.center_stage
    assert telemetry.parentWidget() is h.inspector_panel
    h._set_interface_mode("standard", persist=False)
    assert h.sidebar_panel.width() == 240
    assert not h.inspector_panel.isHidden()
    assert core._state == "generating"
    h.close()


def test_mode_selection_persists_and_invalid_mode_falls_back():
    h = _ModeHarness()
    h._set_interface_mode("immersive", persist=True)
    assert h.config.interface_mode == "immersive"
    assert h.storage.saved == 1
    h._set_interface_mode("not-a-mode", persist=True)
    assert h.config.interface_mode == "standard"
    assert h.storage.saved == 2
    h.close()


def test_interface_preferences_round_trip_through_local_storage(tmp_path):
    storage = Storage(tmp_path / "interface.db")
    try:
        config = AppConfig(interface_mode="immersive", immersive_telemetry_expanded=True)
        storage.save_config(config)
        restored = storage.load_config()
        assert restored.interface_mode == "immersive"
        assert restored.immersive_telemetry_expanded is True
    finally:
        storage.close()


def test_fullscreen_and_escape_restore_previous_interface_mode():
    h = _ModeHarness()
    h._set_interface_mode("compact", persist=False)
    h._set_interface_mode("immersive", persist=False)
    h.exit_fullscreen_or_immersive()
    assert h._interface_mode == "compact"
    h.toggle_fullscreen()
    assert h.isFullScreen()
    h.exit_fullscreen_or_immersive()
    assert not h.isFullScreen()
    assert h._interface_mode == "compact"
    h.close()


def test_theme_switching_and_small_immersive_layout_keep_core_responsive():
    h = _ModeHarness()
    for theme_name in ("aster", "jarvis", "ultron", "matrix"):
        h.core_widget.set_theme(get_theme(theme_name))
        assert h.core_widget._theme.key == theme_name
    h.resize(420, 420)
    h._set_interface_mode("immersive", persist=False)
    # Minimum size must be nonzero so the layout cannot collapse the core to 0×0.
    assert h.core_widget.minimumWidth() > 0
    assert h.core_widget.minimumHeight() > 0
    assert h.core_widget.parentWidget() is h.immersive_core_slot
    h.core_widget.set_state("recording", "Recording microphone audio")
    assert h.core_widget._state == "recording"
    h.close()


def test_mode_switches_preserve_inference_recording_and_speaking_state():
    h = _ModeHarness()
    core, dock = h.core_widget, h.dock_wrap
    for state, subtitle in (
        ("generating", "Generating response"),
        ("recording", "Recording microphone audio"),
        ("speaking", "Speaking response"),
    ):
        core.set_state(state, subtitle)
        h._set_interface_mode("immersive", persist=False)
        assert core._state == state
        assert h.core_widget is core and h.dock_wrap is dock
        h._set_interface_mode("standard", persist=False)
        assert core._state == state
        assert h.core_widget is core and h.dock_wrap is dock
    h.close()


def test_immersive_core_slot_layout_does_not_collapse_core_to_zero():
    """Regression: Qt.AlignCenter on addWidget collapses an Expanding widget to 0x0.

    _move_core_to_immersive must NOT pass Qt.AlignCenter to addWidget and must
    set a nonzero minimumSize so the layout always gives the core a paintable
    area.  This test checks the minimum constraint and that sizeHint is nonzero
    so the layout geometry pass has a preferred size to work with.
    """
    h = _ModeHarness()
    h._set_interface_mode("immersive", persist=False)
    core = h.core_widget
    # Minimum must be > 0 so the layout cannot collapse the widget.
    assert core.minimumWidth() > 0, "minimumWidth must be nonzero in Immersive mode"
    assert core.minimumHeight() > 0, "minimumHeight must be nonzero in Immersive mode"
    # sizeHint must be nonzero so the layout geometry pass has a preferred size.
    assert core.sizeHint().width() > 0
    assert core.sizeHint().height() > 0
    # Widget must be in the correct parent slot.
    assert core.parentWidget() is h.immersive_core_slot
    # Round-trip must restore the sidebar minimums.
    h._set_interface_mode("standard", persist=False)
    assert core.minimumWidth() >= 216
    assert core.minimumHeight() >= 210
    h.close()
