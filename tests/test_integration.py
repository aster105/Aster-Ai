"""Offscreen integration checks for V2.0.5.3 across main-window subsystems.

These tests use fakes for LM Studio, audio hardware, and the hardware monitor;
they validate wiring/lifecycle, not live models, devices, or target hardware.
"""

from __future__ import annotations

import json
import os
import threading
import time
from types import SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEventLoop, Qt, QTimer
from PySide6.QtWidgets import QApplication

import aster_ai.ui.main_window as main_window_module
from aster_ai.config import NOTES_DIR, AppConfig
from aster_ai.llm_client import ModelInfo
from aster_ai.monitor import HardwareStats
from aster_ai.storage import Storage
from aster_ai.ui import main_window as mw
from aster_ai.ui.dialogs import SettingsDialog
from aster_ai.ui.theme import THEMES, get_theme
from aster_ai.voice import VoiceCapabilities


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _pump(app, ms: int = 40) -> None:
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()
    app.processEvents()


def _wait_until(app, predicate, timeout: float = 4.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        _pump(app, 15)
    return bool(predicate())


def _models() -> list[ModelInfo]:
    return [
        ModelInfo("google/gemma-4-e2b", "Gemma 4 E2B", "llm", size_bytes=600_000_000, max_context_length=8192),
        ModelInfo(
            "phi-4-mini-reasoning",
            "Phi-4 Mini Reasoning",
            "llm",
            size_bytes=600_000_000,
            max_context_length=8192,
            reasoning=True,
            reasoning_options=["off", "on", "low", "medium", "high"],
            reasoning_default="medium",
        ),
        ModelInfo("dataqwen2.5-coder-3b-instruct", "Qwen Coder", "llm", size_bytes=600_000_000, max_context_length=8192),
        ModelInfo(
            "functiongemma-270m-it",
            "FunctionGemma 270M",
            "llm",
            size_bytes=290_000_000,
            max_context_length=8192,
            tool_use=True,
        ),
        ModelInfo(
            "text-embedding-embeddinggemma-300m",
            "EmbeddingGemma",
            "embedding",
            size_bytes=300_000_000,
            max_context_length=8192,
        ),
    ]


class FakeMonitor:
    def __init__(self) -> None:
        self.started = 0
        self.stopped = 0
        self.pause_calls: list[bool] = []
        self.snapshot_calls = 0
        self.latest = HardwareStats(
            cpu_percent=12.5,
            ram_used_gb=2.0,
            ram_total_gb=16.0,
            ram_percent=12.5,
            cpu_name="Fake CPU",
            gpu_name="Fake GPU",
            gpu_percent=10.0,
            vram_used_mb=100.0,
            vram_total_mb=2048.0,
            gpu_status="live",
            timestamp=time.time(),
            app_cpu_percent=1.5,
            app_ram_mb=99.0,
        )

    def start(self) -> None:
        self.started += 1

    def stop(self) -> None:
        self.stopped += 1

    def set_paused(self, paused: bool) -> None:
        self.pause_calls.append(paused)

    def snapshot(self) -> HardwareStats:
        self.snapshot_calls += 1
        self.latest.timestamp = time.time()
        return self.latest


class FakeVoice:
    capabilities = VoiceCapabilities(
        tts_available=True,
        tts_backend="fake",
        stt_available=True,
        stt_backend="fake",
        stt_note="fake",
    )

    def __init__(self) -> None:
        self.shutdown_calls = 0
        self.cancel_calls = 0
        self.stop_speaking_calls = 0
        self.speak_calls: list[tuple[str, dict]] = []
        self.record_calls: list[dict] = []

    def set_model_paths(self, _paths) -> None:
        pass

    def get_audio_amplitude(self) -> tuple[float, float]:
        return (0.0, 0.0)

    def stop_speaking(self) -> None:
        self.stop_speaking_calls += 1

    def cancel_voice_operation(self) -> None:
        self.cancel_calls += 1

    def stop_listening(self) -> None:
        pass

    def record_and_transcribe_async(self, **kwargs) -> bool:
        self.record_calls.append(kwargs)
        return True

    def speak_async(self, text: str, **kwargs) -> None:
        self.speak_calls.append((text, kwargs))
        if kwargs.get("on_start"):
            kwargs["on_start"]()
        if kwargs.get("on_done"):
            kwargs["on_done"]()

    def shutdown(self, timeout: float = 0.2) -> bool:
        self.shutdown_calls += 1
        return True


class FakeClient:
    def __init__(self) -> None:
        self.discover_calls = 0
        self.stream_calls: list[dict] = []
        self.ensure_calls: list[tuple[str, dict]] = []
        self.chat_once_calls = 0
        self.chunks = ["Hello", " ", "world"]
        self.reasoning: list[str] = []
        self.block_event: threading.Event | None = None
        self.discover_block: threading.Event | None = None
        self.chat_once_response = None

    def update_endpoint(self, *_args, **_kwargs) -> None:
        pass

    def discover_models(self) -> list[ModelInfo]:
        self.discover_calls += 1
        if self.discover_block is not None:
            self.discover_block.wait(2.0)
        return _models()

    def ensure_single_llm_loaded(self, model_id: str, **kwargs) -> None:
        self.ensure_calls.append((model_id, kwargs))

    def chat_once(self, *_args, **_kwargs):
        self.chat_once_calls += 1
        if self.chat_once_response is None:
            raise RuntimeError("no configured fake tool call")
        return self.chat_once_response

    def stream_chat(
        self,
        model_id,
        messages,
        temperature=None,
        max_tokens=None,
        stop_event=None,
        on_reasoning=None,
        reasoning_effort=None,
    ):
        self.stream_calls.append(
            {
                "model_id": model_id,
                "messages": messages,
                "stop_event": stop_event,
                "reasoning_effort": reasoning_effort,
            }
        )
        for reasoning_chunk in self.reasoning:
            if on_reasoning:
                on_reasoning(reasoning_chunk)
        if self.block_event is not None:
            while not self.block_event.is_set() and not (stop_event and stop_event.is_set()):
                time.sleep(0.01)
        for chunk in self.chunks:
            if stop_event and stop_event.is_set():
                return
            yield chunk


class GatedClient(FakeClient):
    """Fake stream with controllable pauses after reasoning and after the first chunk."""

    def __init__(self) -> None:
        super().__init__()
        self.reasoning_emitted = threading.Event()
        self.release_reasoning = threading.Event()
        self.first_chunk_emitted = threading.Event()
        self.release_chunks = threading.Event()

    @staticmethod
    def _wait_gate(gate: threading.Event, stop_event: threading.Event | None) -> None:
        while not gate.is_set() and not (stop_event and stop_event.is_set()):
            time.sleep(0.01)

    def stream_chat(
        self,
        model_id,
        messages,
        temperature=None,
        max_tokens=None,
        stop_event=None,
        on_reasoning=None,
        reasoning_effort=None,
    ):
        self.stream_calls.append(
            {
                "model_id": model_id,
                "messages": messages,
                "stop_event": stop_event,
                "reasoning_effort": reasoning_effort,
            }
        )
        for reasoning_chunk in self.reasoning:
            if stop_event and stop_event.is_set():
                return
            if on_reasoning:
                on_reasoning(reasoning_chunk)
            self.reasoning_emitted.set()
            self._wait_gate(self.release_reasoning, stop_event)
            if stop_event and stop_event.is_set():
                return
        for index, chunk in enumerate(self.chunks):
            if stop_event and stop_event.is_set():
                return
            yield chunk
            if index == 0 and len(self.chunks) > 1:
                self.first_chunk_emitted.set()
                self._wait_gate(self.release_chunks, stop_event)


def _conv_item(win, conv_id: str):
    for index in range(win.conv_list.count()):
        item = win.conv_list.item(index)
        if item.data(Qt.UserRole) == conv_id:
            return item
    return None


def _make_window(monkeypatch, tmp_path, *, client=None, voice=None, config=None, db_name="integration.db"):
    storage = Storage(tmp_path / db_name)
    if config is not None:
        storage.save_config(config)
    monkeypatch.setattr(mw, "Storage", lambda: storage)
    monitor = FakeMonitor()
    monitor_holder = {"instance": monitor}
    monkeypatch.setattr(mw, "HardwareMonitor", lambda: monitor_holder["instance"])
    voice = voice or FakeVoice()
    monkeypatch.setattr(mw, "VoiceEngine", lambda: voice)
    client = client or FakeClient()
    monkeypatch.setattr(mw, "LMStudioClient", lambda *_a, **_kw: client)
    monkeypatch.setattr(mw, "temperature_readings", lambda: {"CPU": None, "GPU": None})
    win = mw.AsterMainWindow()
    return win, monitor, voice, client, storage


def _close_window(app, win) -> None:
    win.close()
    app.processEvents()
    assert _wait_until(app, lambda: win._allow_close, timeout=3.0), "window shutdown timed out"
    win.deleteLater()
    app.processEvents()


def test_offscreen_text_reasoning_model_switch_cancel_tts_and_resource_mode(app, monkeypatch, tmp_path):
    voice = FakeVoice()
    client = FakeClient()
    config = AppConfig(tts_enabled=True, auto_load_models=True, resource_management_mode="strict")
    win, monitor, _, _, storage = _make_window(
        monkeypatch, tmp_path, client=client, voice=voice, config=config
    )
    try:
        states: list[str] = []
        win.core_widget.activity_changed.connect(lambda state, _subtitle: states.append(state))
        win.show()
        _pump(app)
        assert _wait_until(app, lambda: bool(win._models)), "startup discovery did not populate models"
        assert win._telemetry_timer.isActive()
        assert monitor.started == 1

        # Standard text inference: primary route, resource mode forwarded, TTS lifecycle, saved history.
        win.input_box.setPlainText("Hello there")
        win.send_message()
        assert _wait_until(
            app,
            lambda: win._worker is not None
            and not win._worker.isRunning()
            and win._active_bubble is None,
        )
        _pump(app, 60)
        assert client.stream_calls[-1]["model_id"] == "google/gemma-4-e2b"
        assert client.ensure_calls[-1][1]["resource_mode"] == "strict"
        assert win.btn_send.text() == "SEND"
        assert voice.speak_calls and voice.speak_calls[-1][0] == "Hello world"
        assert "speaking" in states and states[-1] == "standby"
        messages = storage.get_messages(win._current_conv_id)
        assert [m.role for m in messages] == ["user", "assistant"]
        assert messages[-1].content == "Hello world"

        # Native/Adaptive/Strict resource policies reach the model-loading admission path.
        for mode in ("native", "adaptive", "strict"):
            win.config.resource_management_mode = mode
            before = len(client.stream_calls)
            win.input_box.setPlainText(f"Resource mode {mode} check")
            win.send_message()
            assert _wait_until(
                app,
                lambda b=before: len(client.stream_calls) > b
                and win._worker is not None
                and not win._worker.isRunning()
                and win._active_bubble is None,
            )
            _pump(app, 60)
            assert client.ensure_calls[-1][1]["resource_mode"] == mode

        # Manual model switch to the reasoning model, saved preference, and reasoning stream state.
        win.cb_quick_model.setCurrentIndex(win.cb_quick_model.findData("phi-4-mini-reasoning"))
        _pump(app, 30)
        assert win.config.auto_route is False
        assert win.config.manual_model_id == "phi-4-mini-reasoning"
        assert win.cb_reasoning_text.isEnabled()
        win.cb_reasoning_text.setCurrentIndex(win.cb_reasoning_text.findData("high"))
        client.reasoning = ["step one"]
        client.chunks = ["Four"]
        before = len(client.stream_calls)
        states.clear()
        win.input_box.setPlainText("Solve 2+2 step-by-step")
        win.send_message()
        assert _wait_until(
            app,
            lambda: len(client.stream_calls) > before
            and win._worker is not None
            and not win._worker.isRunning()
            and win._active_bubble is None,
        )
        _pump(app, 60)
        assert client.stream_calls[-1]["model_id"] == "phi-4-mini-reasoning"
        assert client.stream_calls[-1]["reasoning_effort"] == "high"
        assert "reasoning" in states and "generating" in states and states[-1] == "standby"
        assert win.config.reasoning_text_preferences["phi-4-mini-reasoning"] == "high"

        # Cancellation stops the active generation and restores the SEND control.
        client.block_event = threading.Event()
        before = len(client.stream_calls)
        win.input_box.setPlainText("Long task")
        win.send_message()
        assert _wait_until(app, lambda: len(client.stream_calls) > before and win._worker.isRunning())
        _pump(app, 60)
        win._on_send_or_stop()
        assert win._stop_event.is_set()
        assert _wait_until(app, lambda: not win._worker.isRunning() and win.btn_send.text() == "SEND")
        _pump(app, 80)
        assert win.core_widget._state in ("standby", "idle")
        client.block_event = None

        _close_window(app, win)
        assert monitor.stopped == 1
        assert voice.shutdown_calls >= 1
    finally:
        if not win._allow_close:
            win._closing = False
            _close_window(app, win)


def test_hidden_inference_keeps_monitor_live_and_returns_visible_telemetry(app, monkeypatch, tmp_path):
    client = FakeClient()
    win, monitor, _, _, storage = _make_window(monkeypatch, tmp_path, client=client)
    try:
        win.show()
        _pump(app)
        assert _wait_until(app, lambda: bool(win._models))
        win.hide()
        _pump(app, 60)
        assert not win._telemetry_timer.isActive()
        assert not win.core_widget._timer.isActive()
        assert monitor.pause_calls == [] and monitor.stopped == 0
        assert win.monitor is monitor

        client.chunks = ["Hidden", " done"]
        before = len(client.stream_calls)
        win.input_box.setPlainText("Background task while hidden")
        win.send_message()
        assert _wait_until(
            app,
            lambda: len(client.stream_calls) > before
            and win._worker is not None
            and not win._worker.isRunning()
            and win._active_bubble is None,
        )
        _pump(app, 80)
        assert win.txt_immersive_response.toPlainText() == "Hidden done"
        assert not win._telemetry_timer.isActive()
        assert monitor.pause_calls == [] and monitor.stopped == 0
        assert storage.get_messages(win._current_conv_id)[-1].content == "Hidden done"

        win.show()
        _pump(app, 60)
        assert win._telemetry_timer.isActive()
        assert win.core_widget._timer.isActive()
        assert monitor.pause_calls == []
        _close_window(app, win)
    finally:
        if not win._allow_close:
            win._closing = False
            _close_window(app, win)


def test_microphone_transcription_inference_and_cancel_lifecycle(app, monkeypatch, tmp_path):
    voice = FakeVoice()
    client = FakeClient()
    win, monitor, _, _, storage = _make_window(monkeypatch, tmp_path, client=client, voice=voice)
    try:
        win.show()
        _pump(app)
        assert _wait_until(app, lambda: bool(win._models))

        win._toggle_mic()
        _pump(app, 20)
        assert win._voice_phase == "recording"
        assert win.btn_mic.text() == "Stop"
        assert win.core_widget._state == "recording"
        assert len(voice.record_calls) == 1
        assert voice.record_calls[0]["on_result"] is not None
        assert voice.record_calls[0]["on_terminal"] is not None

        win._on_voice_stage("Recording")
        win._on_voice_stage("Preparing audio")
        win._on_voice_stage("Transcribing")
        assert win._voice_phase == "processing" and win.btn_mic.text() == "Cancel"
        win._on_stt_result("transcribed prompt")
        before = len(client.stream_calls)
        assert _wait_until(app, lambda: len(client.stream_calls) > before)
        win._on_voice_terminal("complete", "transcribed prompt")
        assert _wait_until(
            app,
            lambda: win._worker is not None
            and not win._worker.isRunning()
            and win._active_bubble is None,
        )
        _pump(app, 80)
        assert win._voice_phase == "idle"
        assert win._voice_generating is False
        assert win.btn_mic.text() == "Mic" and win.btn_mic.isEnabled()
        assert win.core_widget._state in ("standby", "idle")
        assert storage.get_messages(win._current_conv_id)[-1].role == "assistant"

        # Cancel a processing transcription: button is disabled until terminal cancellation.
        win._toggle_mic()
        win._on_voice_stage("Preparing audio")
        win._toggle_mic()
        _pump(app, 20)
        assert win._voice_phase == "cancelling"
        assert win.btn_mic.text() == "Cancel" and not win.btn_mic.isEnabled()
        assert voice.cancel_calls >= 1
        win._on_voice_terminal("cancelled", "cancel requested")
        _pump(app, 20)
        assert win._voice_phase == "idle"
        assert win.btn_mic.text() == "Mic" and win.btn_mic.isEnabled()
        assert win.core_widget._state in ("standby", "idle")
        _close_window(app, win)
        assert monitor.stopped == 1
    finally:
        if not win._allow_close:
            win._closing = False
            _close_window(app, win)


def test_modes_themes_fullscreen_minimize_restore_and_shutdown_cleanup(app, monkeypatch, tmp_path):
    win, monitor, voice, client, storage = _make_window(monkeypatch, tmp_path)
    try:
        win.show()
        _pump(app)
        assert _wait_until(app, lambda: bool(win._models))
        core, dock, telemetry = win.core_widget, win.dock_wrap, win.telemetry
        initial_timers = len(win.findChildren(QTimer))
        win.core_widget.set_state("generating", "Receiving response")

        for mode in ("compact", "immersive", "standard"):
            win._set_interface_mode(mode, persist=False)
            _pump(app, 40)
            assert win.core_widget is core
            assert win.dock_wrap is dock
            assert win.telemetry is telemetry
            assert win.core_widget._timer.isActive()
        assert win.telemetry.isVisible()

        win.config.immersive_telemetry_expanded = True
        win._set_interface_mode("immersive", persist=False)
        _pump(app, 40)
        assert telemetry.parentWidget() is win.immersive_telemetry_panel
        win._set_interface_mode("standard", persist=False)
        _pump(app, 40)
        assert telemetry.parentWidget() is win.inspector_panel
        assert core._state == "generating"

        for theme_name in THEMES:
            win._apply_theme(theme_name)
            _pump(app, 15)
            assert win.theme.key == theme_name
            assert win.core_widget._theme.key == theme_name
        win.toggle_theme()
        assert storage.load_config().theme == win.theme.key

        win.showMinimized()
        _pump(app, 60)
        assert win.isMinimized()
        assert not win._telemetry_timer.isActive()
        assert not win.core_widget._timer.isActive()
        assert monitor.pause_calls == [] and monitor.stopped == 0
        win.showNormal()
        _pump(app, 60)
        assert win._telemetry_timer.isActive()
        assert win.core_widget._timer.isActive()
        assert monitor.pause_calls == []

        win.toggle_fullscreen()
        _pump(app, 50)
        assert win.isFullScreen()
        win.toggle_fullscreen()
        _pump(app, 50)
        assert not win.isFullScreen()

        assert len(win.findChildren(QTimer)) == initial_timers
        # Start a background worker and ensure shutdown cleans up timers, monitor, and voice.
        client.block_event = threading.Event()
        before = len(client.stream_calls)
        win.input_box.setPlainText("Shutdown active request")
        win.send_message()
        assert _wait_until(app, lambda: len(client.stream_calls) > before and win._worker.isRunning())
        win.close()
        client.block_event.set()
        assert _wait_until(app, lambda: win._allow_close, timeout=3.0)
        _pump(app, 60)
        assert not win._telemetry_timer.isActive()
        assert not win._stream_flush_timer.isActive()
        assert not win._close_poll_timer.isActive()
        assert not win.core_widget._timer.isActive()
        assert monitor.stopped == 1
        assert voice.shutdown_calls >= 1
        assert not (win._worker and win._worker.isRunning())
        assert not (win._discovery_worker and win._discovery_worker.isRunning())
        win.deleteLater()
        app.processEvents()
    finally:
        if not win._allow_close:
            win._closing = False
            if win._worker:
                win._worker.wait(500)
            if win._discovery_worker:
                win._discovery_worker.wait(500)


def test_early_shutdown_cancels_startup_discovery_and_repeated_refresh_has_no_duplicate_worker(
    app, monkeypatch, tmp_path
):
    client = FakeClient()
    win, monitor, _, _, _ = _make_window(monkeypatch, tmp_path, client=client)
    try:
        win.close()
        assert _wait_until(app, lambda: win._allow_close, timeout=2.0)
        _pump(app, 350)
        assert client.discover_calls == 0
        assert monitor.stopped == 1
        win.deleteLater()
        app.processEvents()
    finally:
        if not win._allow_close:
            win._closing = False
            _close_window(app, win)

    client = FakeClient()
    win, monitor, _, _, _ = _make_window(
        monkeypatch, tmp_path, client=client, db_name="second.db"
    )
    try:
        win.show()
        _pump(app)
        assert _wait_until(app, lambda: bool(win._models))
        client.discover_block = threading.Event()
        before = client.discover_calls
        win.refresh_models()
        assert _wait_until(
            app,
            lambda: client.discover_calls == before + 1
            and win._discovery_worker is not None
            and win._discovery_worker.isRunning(),
        )
        first_worker = win._discovery_worker
        win.refresh_models()
        _pump(app, 30)
        assert client.discover_calls == before + 1
        assert win._discovery_worker is first_worker
        client.discover_block.set()
        assert _wait_until(app, lambda: not first_worker.isRunning())
        client.discover_block = None

        # Repeated show/hide/minimize cycles must not add timers or media workers.
        timers_before = len(win.findChildren(QTimer))
        for _ in range(3):
            win.hide()
            _pump(app, 20)
            win.show()
            _pump(app, 20)
            win.showMinimized()
            _pump(app, 20)
            win.showNormal()
            _pump(app, 20)
        assert len(win.findChildren(QTimer)) == timers_before
        assert client.discover_calls == before + 1
        assert monitor.started == 1
        _close_window(app, win)
    finally:
        if not win._allow_close:
            win._closing = False
            try:
                _close_window(app, win)
            except Exception:
                pass


def test_memory_retrieval_and_permissioned_system_status_tool_while_hidden(app, monkeypatch, tmp_path):
    client = FakeClient()
    config = AppConfig(memory_enabled=True, memory_auto_index=False, tools_enabled=True)
    win, monitor, _, _, storage = _make_window(
        monkeypatch, tmp_path, client=client, config=config
    )
    try:
        win.show()
        _pump(app)
        assert _wait_until(app, lambda: bool(win._models))
        win.hide()
        _pump(app, 40)

        # Read-only get_system_status tool executes from the worker and reads live monitor data.
        client.chat_once_response = {
            "choices": [
                {
                    "message": {
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "get_system_status",
                                    "arguments": "{}",
                                }
                            }
                        ]
                    }
                }
            ]
        }
        client.chunks = ["System is healthy"]
        before = len(client.stream_calls)
        win.input_box.setPlainText("what is the system status cpu usage?")
        win.send_message()
        assert _wait_until(
            app,
            lambda: len(client.stream_calls) > before
            and win._worker is not None
            and not win._worker.isRunning()
            and win._active_bubble is None,
        )
        _pump(app, 80)
        assert monitor.snapshot_calls >= 1
        assert monitor.pause_calls == [] and monitor.stopped == 0
        audit = storage.list_tool_audit(limit=5)
        assert audit and audit[0].tool_name == "get_system_status" and audit[0].status == "ok"
        tool_messages = [m for m in storage.get_messages(win._current_conv_id) if m.role == "tool"]
        assert tool_messages and "Fake CPU" in tool_messages[-1].content

        # Permissioned create_note is denied by explicit dialog rejection; no file is written.
        shown_requests = []

        class FakePermissionDialog:
            Accepted = 1
            Rejected = 0

            def __init__(self, request, _theme, _parent):
                shown_requests.append(request)

            def setStyleSheet(self, _sheet):
                pass

            def exec(self):
                return self.Rejected

        monkeypatch.setattr(main_window_module, "PermissionDialog", FakePermissionDialog)
        note_name = "v2053_denied_note.md"
        note_path = NOTES_DIR / note_name
        if note_path.exists():
            note_path.unlink()
        client.chat_once_response = {
            "choices": [
                {
                    "message": {
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "create_note",
                                    "arguments": json.dumps(
                                        {"filename": note_name, "content": "must not be written"}
                                    ),
                                }
                            }
                        ]
                    }
                }
            ]
        }
        client.chunks = ["Denied result"]
        before = len(client.stream_calls)
        win.input_box.setPlainText(f"save note {note_name}")
        win.send_message()
        assert _wait_until(
            app,
            lambda: len(client.stream_calls) > before
            and win._worker is not None
            and not win._worker.isRunning()
            and win._active_bubble is None,
        )
        _pump(app, 80)
        assert len(shown_requests) == 1
        assert shown_requests[0].requires_approval is True
        assert not note_path.exists()
        denied_audit = storage.list_tool_audit(limit=5)
        assert denied_audit and denied_audit[0].tool_name == "create_note"
        assert denied_audit[0].status == "denied" and denied_audit[0].approved is False
        tool_messages = [m for m in storage.get_messages(win._current_conv_id) if m.role == "tool"]
        assert tool_messages and "denied" in tool_messages[-1].content

        # Explicit approval writes the sandboxed note and records an approved audit entry.
        class ApprovingPermissionDialog(FakePermissionDialog):
            def exec(self):
                return self.Accepted

        monkeypatch.setattr(main_window_module, "PermissionDialog", ApprovingPermissionDialog)
        approved_name = "v2053_approved_note.md"
        approved_path = NOTES_DIR / approved_name
        if approved_path.exists():
            approved_path.unlink()
        client.chat_once_response = {
            "choices": [
                {
                    "message": {
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "create_note",
                                    "arguments": json.dumps(
                                        {"filename": approved_name, "content": "approved content"}
                                    ),
                                }
                            }
                        ]
                    }
                }
            ]
        }
        client.chunks = ["Note saved"]
        before = len(client.stream_calls)
        win.input_box.setPlainText(f"save note {approved_name}")
        win.send_message()
        assert _wait_until(
            app,
            lambda: len(client.stream_calls) > before
            and win._worker is not None
            and not win._worker.isRunning()
            and win._active_bubble is None,
        )
        _pump(app, 80)
        try:
            assert approved_path.exists()
            assert "approved content" in approved_path.read_text(encoding="utf-8")
            approved_audit = storage.list_tool_audit(limit=5)
            assert approved_audit and approved_audit[0].tool_name == "create_note"
            assert approved_audit[0].status == "ok" and approved_audit[0].approved is True
        finally:
            if approved_path.exists():
                approved_path.unlink()

        # Memory retrieval injects the retrieved hit into the shared system context.
        storage.insert_memory(
            "User prefers concise answers",
            "text-embedding-embeddinggemma-300m",
            3,
            b"",
            kind="fact",
        )
        hit = SimpleNamespace(kind="fact", score=0.91, text="User prefers concise answers")
        win.memory.search = lambda **_kwargs: [hit]
        client.chat_once_response = None
        client.chunks = ["Concise reply"]
        before = len(client.stream_calls)
        win.input_box.setPlainText("Please answer concisely now")
        win.send_message()
        assert _wait_until(
            app,
            lambda: len(client.stream_calls) > before
            and win._worker is not None
            and not win._worker.isRunning()
            and win._active_bubble is None,
        )
        _pump(app, 60)
        context = client.stream_calls[-1]["messages"][0]["content"]
        assert "User prefers concise answers" in context

        win.show()
        _pump(app, 40)
        _close_window(app, win)
    finally:
        if not win._allow_close:
            win._closing = False
            _close_window(app, win)


def test_immersive_typed_prompt_displays_immediately_without_duplicates(app, monkeypatch, tmp_path):
    client = FakeClient()
    config = AppConfig(interface_mode="immersive")
    win, monitor, _, _, storage = _make_window(
        monkeypatch, tmp_path, client=client, config=config
    )
    try:
        win.show()
        _pump(app)
        assert _wait_until(app, lambda: bool(win._models))
        assert win._interface_mode == "immersive"
        assert win.lbl_immersive_transcript.isVisible()

        prompt = "Question from immersive <mode> & display"
        win.input_box.setPlainText(prompt)
        win.send_message()
        # The user prompt must appear immediately, before inference completes.
        assert win.lbl_immersive_transcript.text() == f"Latest input: {prompt}"
        assert win.lbl_immersive_transcript.isVisible()
        user_bubbles = [b for b in win.chat_view._bubbles if b.role == "user"]
        assert len(user_bubbles) == 1 and user_bubbles[0].raw_text == prompt

        assert _wait_until(
            app,
            lambda: win._worker is not None
            and not win._worker.isRunning()
            and win._active_bubble is None,
        )
        _pump(app, 80)
        assert win.lbl_immersive_transcript.text() == f"Latest input: {prompt}"
        assert win.txt_immersive_response.toPlainText() == "Hello world"
        messages = storage.get_messages(win._current_conv_id)
        assert [m.role for m in messages] == ["user", "assistant"]
        assert messages[0].content == prompt
        assert len(win.chat_view._bubbles) == 2

        # Switching layouts must preserve history and the displayed prompt without
        # appending duplicate message widgets.
        for mode in ("compact", "standard", "immersive"):
            win._set_interface_mode(mode, persist=False)
            _pump(app, 30)
            assert win.lbl_immersive_transcript.text() == f"Latest input: {prompt}"
            assert win.txt_immersive_response.toPlainText() == "Hello world"
            assert len(win.chat_view._bubbles) == 2
            assert len(storage.get_messages(win._current_conv_id)) == 2
        _close_window(app, win)
    finally:
        if not win._allow_close:
            win._closing = False
            _close_window(app, win)


def test_immersive_voice_prompt_displays_and_keeps_core_activity_status_separate(
    app, monkeypatch, tmp_path
):
    voice = FakeVoice()
    client = FakeClient()
    config = AppConfig(interface_mode="immersive")
    win, _, _, _, storage = _make_window(
        monkeypatch, tmp_path, client=client, voice=voice, config=config
    )
    try:
        win.show()
        _pump(app)
        assert _wait_until(app, lambda: bool(win._models))

        win._toggle_mic()
        win._on_voice_stage("Recording")
        assert win.lbl_immersive_transcript.text() == "Latest input: No prompt yet"
        win._on_voice_stage("Transcribing")
        assert win.lbl_immersive_transcript.text() == "Latest input: No prompt yet"

        spoken_prompt = "voice captured prompt"
        win._on_stt_result(spoken_prompt)
        assert win.lbl_immersive_transcript.text() == f"Voice transcript: {spoken_prompt}"
        user_bubbles = [b for b in win.chat_view._bubbles if b.role == "user"]
        assert len(user_bubbles) == 1 and user_bubbles[0].raw_text == spoken_prompt

        win._on_voice_stage("Complete")
        win._on_voice_terminal("complete", spoken_prompt)
        assert win.lbl_immersive_transcript.text() == f"Voice transcript: {spoken_prompt}"
        assert _wait_until(
            app,
            lambda: win._worker is not None
            and not win._worker.isRunning()
            and win._active_bubble is None,
        )
        _pump(app, 80)
        assert win.txt_immersive_response.toPlainText() == "Hello world"
        assert win.lbl_immersive_transcript.text() == f"Voice transcript: {spoken_prompt}"
        assert len([b for b in win.chat_view._bubbles if b.role == "user"]) == 1
        messages = storage.get_messages(win._current_conv_id)
        assert [m.role for m in messages] == ["user", "assistant"]
        assert messages[0].content == spoken_prompt
        _close_window(app, win)
    finally:
        if not win._allow_close:
            win._closing = False
            _close_window(app, win)


def test_immersive_sync_across_conversations_and_streaming_reasoning(
    app, monkeypatch, tmp_path
):
    client = FakeClient()
    config = AppConfig(interface_mode="immersive", auto_route=False, manual_model_id="phi-4-mini-reasoning")
    win, _, _, _, storage = _make_window(
        monkeypatch, tmp_path, client=client, config=config
    )
    try:
        win.show()
        _pump(app)
        assert _wait_until(app, lambda: bool(win._models))
        first_conv = win._current_conv_id

        win.input_box.setPlainText("First conversation prompt")
        win.send_message()
        assert _wait_until(
            app,
            lambda: win._worker is not None
            and not win._worker.isRunning()
            and win._active_bubble is None,
        )
        _pump(app, 80)
        assert win.txt_immersive_response.toPlainText() == "Hello world"

        win.new_conversation()
        _pump(app, 30)
        assert win._current_conv_id != first_conv
        assert win.lbl_immersive_transcript.text() == "Latest input: No prompt yet"
        assert win.txt_immersive_response.toPlainText() == ""

        # Streaming and reasoning must remain separate and survive layout switches.
        client.reasoning = ["hidden chain of thought"]
        client.chunks = ["Streamed", " answer"]
        client.block_event = threading.Event()
        before = len(client.stream_calls)
        second_prompt = "Second streaming prompt"
        second_conv = win._current_conv_id
        win.input_box.setPlainText(second_prompt)
        win.send_message()
        assert win.lbl_immersive_transcript.text() == f"Latest input: {second_prompt}"
        assert _wait_until(app, lambda: len(client.stream_calls) > before and win._worker.isRunning())
        _pump(app, 80)
        assert win._active_bubble is not None
        assert "hidden chain of thought" in win._active_bubble.txt_reasoning.toPlainText()

        for mode in ("standard", "immersive"):
            win._set_interface_mode(mode, persist=False)
            _pump(app, 30)
            assert win.lbl_immersive_transcript.text() == f"Latest input: {second_prompt}"
            assert "hidden chain of thought" not in win.txt_immersive_response.toPlainText()
            assert win._active_bubble is not None
            assert "hidden chain of thought" in win._active_bubble.txt_reasoning.toPlainText()
            assert len([b for b in win.chat_view._bubbles if b.role == "user"]) == 1

        client.block_event.set()
        assert _wait_until(
            app,
            lambda: win._worker is not None
            and not win._worker.isRunning()
            and win._active_bubble is None,
        )
        _pump(app, 80)
        client.block_event = None
        assert win.txt_immersive_response.toPlainText() == "Streamed answer"
        assert win.lbl_immersive_transcript.text() == f"Latest input: {second_prompt}"
        assert len(win.chat_view._bubbles) == 2
        second_messages = storage.get_messages(second_conv)
        assert [m.role for m in second_messages] == ["user", "assistant"]
        assert second_messages[-1].content == "Streamed answer"

        # Opening an earlier conversation in Immersive must replace both displays
        # with that conversation's latest user/assistant messages.
        win._open_conversation(first_conv)
        _pump(app, 30)
        assert win._interface_mode == "immersive"
        assert win.lbl_immersive_transcript.text() == "Latest input: First conversation prompt"
        assert win.txt_immersive_response.toPlainText() == "Hello world"
        assert len(win.chat_view._bubbles) == 2
        _close_window(app, win)
    finally:
        if not win._allow_close:
            win._closing = False
            _close_window(app, win)


def test_reasoning_persists_restores_across_conversations_and_modes_without_duplicates(
    app, monkeypatch, tmp_path
):
    voice = FakeVoice()
    client = FakeClient()
    config = AppConfig(
        auto_route=False,
        manual_model_id="phi-4-mini-reasoning",
        tts_enabled=True,
        memory_enabled=True,
        memory_auto_index=True,
        memory_selective_index=False,
    )
    monkeypatch.setattr(
        mw.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=64 * 1024**3),
    )
    win, _, _, _, storage = _make_window(
        monkeypatch, tmp_path, client=client, voice=voice, config=config
    )
    indexed_memory_texts: list[str] = []
    try:
        win.memory.add_memory = lambda **kwargs: (
            indexed_memory_texts.append(kwargs.get("text", "")) or 1
        )
        win.show()
        _pump(app)
        assert _wait_until(app, lambda: bool(win._models))

        reasoning_text = "hidden step one + step two"
        client.reasoning = ["hidden step one", " + step two"]
        client.chunks = ["Visible", " answer"]
        win.input_box.setPlainText("Explain the reasoning persistence test clearly")
        win.send_message()
        assert _wait_until(
            app,
            lambda: win._worker is not None
            and not win._worker.isRunning()
            and win._active_bubble is None,
        )
        _pump(app, 80)
        first_conv = win._current_conv_id
        messages = storage.get_messages(first_conv)
        assert [m.role for m in messages] == ["user", "assistant"]
        assert messages[-1].content == "Visible answer"
        assert messages[-1].reasoning == reasoning_text
        assert reasoning_text not in messages[-1].content
        assert (
            storage._conn.execute(
                "SELECT COUNT(*) FROM message_reasoning WHERE conversation_id = ?",
                (first_conv,),
            ).fetchone()[0]
            == 1
        )
        # Reasoning must not be spoken or copied into semantic memory indexing.
        assert voice.speak_calls and voice.speak_calls[-1][0] == "Visible answer"
        assert all(reasoning_text not in spoken for spoken, _kwargs in voice.speak_calls)
        assert indexed_memory_texts and "Visible answer" in indexed_memory_texts[-1]
        assert reasoning_text not in indexed_memory_texts[-1]

        first_assistant_bubble = [
            bubble for bubble in win.chat_view._bubbles if bubble.role == "assistant"
        ][0]
        assert first_assistant_bubble.raw_reasoning == reasoning_text
        assert not first_assistant_bubble.btn_reasoning.isHidden()
        assert not first_assistant_bubble.btn_reasoning.isChecked()
        assert first_assistant_bubble.txt_reasoning.isHidden()
        first_assistant_bubble.btn_reasoning.setChecked(True)
        _pump(app, 20)
        assert first_assistant_bubble.txt_reasoning.isVisible()
        first_assistant_bubble.btn_reasoning.setChecked(False)
        _pump(app, 20)

        # The next request carries the assistant's visible answer in model context,
        # never its persisted reasoning.
        client.reasoning = []
        client.chunks = ["Followup", " answer"]
        before = len(client.stream_calls)
        win.input_box.setPlainText("Ask a followup in the same conversation")
        win.send_message()
        assert _wait_until(
            app,
            lambda: len(client.stream_calls) > before
            and win._worker is not None
            and not win._worker.isRunning()
            and win._active_bubble is None,
        )
        _pump(app, 60)
        context_text = "\n".join(
            str(item.get("content", "")) for item in client.stream_calls[-1]["messages"]
        )
        assert "Visible answer" in context_text
        assert reasoning_text not in context_text
        messages = storage.get_messages(first_conv)
        assert [m.role for m in messages] == ["user", "assistant", "user", "assistant"]
        assert messages[1].reasoning == reasoning_text
        assert messages[3].reasoning == ""
        assert win.chat_view._bubbles[-1].raw_reasoning == ""
        assert win.chat_view._bubbles[-1].btn_reasoning.isHidden()

        # A second conversation has no reasoning; switching back restores the first.
        win.new_conversation()
        _pump(app, 20)
        second_conv = win._current_conv_id
        client.chunks = ["Fresh", " reply"]
        win.input_box.setPlainText("Second session without reasoning output")
        win.send_message()
        assert _wait_until(
            app,
            lambda: win._worker is not None
            and not win._worker.isRunning()
            and win._active_bubble is None,
        )
        _pump(app, 60)
        assert storage.get_messages(second_conv)[-1].reasoning == ""

        win._open_conversation(first_conv)
        _pump(app, 40)
        bubbles = win.chat_view._bubbles
        assert [bubble.role for bubble in bubbles] == ["user", "assistant", "user", "assistant"]
        restored = bubbles[1]
        assert restored.raw_text == "Visible answer"
        assert restored.raw_reasoning == reasoning_text
        assert not restored.btn_reasoning.isHidden()
        assert restored.txt_reasoning.isHidden()
        assert "Show reasoning" in restored.btn_reasoning.text()
        assert bubbles[3].raw_reasoning == "" and bubbles[3].btn_reasoning.isHidden()
        assert (
            storage._conn.execute(
                "SELECT COUNT(*) FROM message_reasoning WHERE conversation_id = ?",
                (first_conv,),
            ).fetchone()[0]
            == 1
        )

        # Collapsible reasoning panels survive all three interface modes and re-opens
        # without appending duplicate reasoning or message entries.
        restored.btn_reasoning.setChecked(True)
        _pump(app, 20)
        assert not restored.txt_reasoning.isHidden()
        for mode in ("compact", "immersive", "standard"):
            win._set_interface_mode(mode, persist=False)
            _pump(app, 30)
            assert win.chat_view._bubbles[1] is restored
            assert restored.raw_reasoning == reasoning_text
            assert not restored.btn_reasoning.isHidden()
            assert restored.btn_reasoning.isChecked()
            assert not restored.txt_reasoning.isHidden()
            assert len(win.chat_view._bubbles) == 4
            assert (
                storage._conn.execute(
                    "SELECT COUNT(*) FROM message_reasoning WHERE conversation_id = ?",
                    (first_conv,),
                ).fetchone()[0]
                == 1
            )
        restored.btn_reasoning.setChecked(False)
        assert restored.txt_reasoning.isHidden()

        win._open_conversation(second_conv)
        _pump(app, 20)
        assert len(win.chat_view._bubbles) == 2
        assert win.chat_view._bubbles[-1].raw_reasoning == ""
        win._open_conversation(first_conv)
        _pump(app, 20)
        assert len(win.chat_view._bubbles) == 4
        assert win.chat_view._bubbles[1].raw_reasoning == reasoning_text

        # Conversation summaries are built from visible message content only.
        summary_conv = storage.create_conversation("Summary check")
        storage.add_message(summary_conv.id, "user", "older summary question")
        storage.add_message(
            summary_conv.id,
            "assistant",
            "older visible answer",
            reasoning="SUMMARY_PRIVATE_REASONING",
        )
        for index in range(8):
            storage.add_message(
                summary_conv.id,
                "user" if index % 2 == 0 else "assistant",
                f"summary filler {index}",
            )
        summary_client = FakeClient()
        summary_client.chunks = ["Concise summary"]
        worker = mw._SummaryWorker(
            summary_client, storage, summary_conv.id, "phi-4-mini-reasoning"
        )
        worker.run()
        summary_prompt = summary_client.stream_calls[-1]["messages"][0]["content"]
        assert "older visible answer" in summary_prompt
        assert "SUMMARY_PRIVATE_REASONING" not in summary_prompt
        assert storage.get_conversation_summary(summary_conv.id)["summary"] == "Concise summary"
        _close_window(app, win)
    finally:
        if not win._allow_close:
            win._closing = False
            _close_window(app, win)


def test_reasoning_restored_after_application_restart(app, monkeypatch, tmp_path):
    db_name = "reasoning_restart.db"
    client = FakeClient()
    client.reasoning = ["restart private reasoning"]
    client.chunks = ["Restart", " visible answer"]
    config = AppConfig(auto_route=False, manual_model_id="phi-4-mini-reasoning")
    win, _, _, _, _ = _make_window(
        monkeypatch, tmp_path, client=client, config=config, db_name=db_name
    )
    try:
        win.show()
        _pump(app)
        assert _wait_until(app, lambda: bool(win._models))
        win.input_box.setPlainText("Persist reasoning before restarting the app")
        win.send_message()
        assert _wait_until(
            app,
            lambda: win._worker is not None
            and not win._worker.isRunning()
            and win._active_bubble is None,
        )
        _pump(app, 60)
        conv_id = win._current_conv_id
        stored = win.storage.get_messages(conv_id)
        assert stored[-1].content == "Restart visible answer"
        assert stored[-1].reasoning == "restart private reasoning"
        _close_window(app, win)
    finally:
        if not win._allow_close:
            win._closing = False
            _close_window(app, win)

    client2 = FakeClient()
    win2, _, _, _, _ = _make_window(
        monkeypatch, tmp_path, client=client2, db_name=db_name
    )
    try:
        win2.show()
        _pump(app)
        assert _wait_until(app, lambda: bool(win2._models))
        _pump(app, 40)
        assert win2._current_conv_id == conv_id
        bubbles = win2.chat_view._bubbles
        assert [bubble.role for bubble in bubbles] == ["user", "assistant"]
        restored = bubbles[1]
        assert restored.raw_text == "Restart visible answer"
        assert restored.raw_reasoning == "restart private reasoning"
        assert not restored.btn_reasoning.isHidden()
        assert restored.txt_reasoning.isHidden()
        assert (
            win2.storage._conn.execute(
                "SELECT COUNT(*) FROM message_reasoning WHERE conversation_id = ?",
                (conv_id,),
            ).fetchone()[0]
            == 1
        )
        restored.btn_reasoning.setChecked(True)
        _pump(app, 20)
        assert restored.txt_reasoning.isVisible()
        for mode in ("compact", "immersive", "standard"):
            win2._set_interface_mode(mode, persist=False)
            _pump(app, 30)
            assert win2.chat_view._bubbles[1] is restored
            assert restored.raw_reasoning == "restart private reasoning"
            assert not restored.btn_reasoning.isHidden()
        _close_window(app, win2)
    finally:
        if not win2._allow_close:
            win2._closing = False
            _close_window(app, win2)


def test_switching_and_new_sessions_during_generation_restore_live_state_and_persist_origin(
    app, monkeypatch, tmp_path
):
    client = GatedClient()
    client.reasoning = ["private reasoning chunk"]
    client.chunks = ["Streamed ", "answer"]
    config = AppConfig(auto_route=False, manual_model_id="phi-4-mini-reasoning")
    win, _, _, _, storage = _make_window(
        monkeypatch, tmp_path, client=client, config=config
    )
    try:
        win.show()
        _pump(app)
        assert _wait_until(app, lambda: bool(win._models))
        first_conv = win._current_conv_id
        prompt = "Long prompt that stays bound to its originating conversation"
        win.input_box.setPlainText(prompt)
        win.send_message()
        assert client.reasoning_emitted.wait(2.0)
        assert _wait_until(
            app,
            lambda: win._active_bubble is not None
            and win._active_bubble.raw_reasoning == "private reasoning chunk",
        )
        assert win._generation_in_progress is True
        assert win._generation_conv_id == first_conv
        first_item = _conv_item(win, first_conv)
        assert first_item is not None and "⏳" in first_item.text()

        # Create a new session during reasoning; it must stay clean while the
        # original session continues in the background.
        win.new_conversation()
        _pump(app, 20)
        second_conv = win._current_conv_id
        assert second_conv != first_conv
        assert win._active_bubble is None
        assert win.chat_view._bubbles == []
        assert win.txt_immersive_response.toPlainText() == ""
        first_item = _conv_item(win, first_conv)
        second_item = _conv_item(win, second_conv)
        assert first_item is not None and "⏳" in first_item.text()
        assert second_item is not None and "⏳" not in second_item.text()

        # A second inference request must be rejected while one is active.
        stream_count = len(client.stream_calls)
        win.input_box.setPlainText("overlapping request must be ignored")
        win.send_message()
        _pump(app, 30)
        assert len(client.stream_calls) == stream_count
        assert win._current_conv_id == second_conv
        assert storage.get_messages(second_conv) == []
        win.input_box.clear()

        # Return to the original session during reasoning: live partial state is restored.
        win._open_conversation(first_conv)
        _pump(app, 30)
        assert [bubble.role for bubble in win.chat_view._bubbles] == ["user", "assistant"]
        live_bubble = win._active_bubble
        assert live_bubble is not None
        assert live_bubble.raw_reasoning == "private reasoning chunk"
        assert win.txt_immersive_response.toPlainText() == ""
        assert win.lbl_immersive_transcript.text() == f"Latest input: {prompt}"

        # Release response streaming and verify updates still belong to the original session.
        client.release_reasoning.set()
        assert _wait_until(
            app,
            lambda: win._active_bubble is not None
            and win._active_bubble.raw_text == "Streamed ",
        )
        assert client.first_chunk_emitted.wait(2.0)
        assert win._active_bubble is live_bubble
        assert win._active_bubble.raw_reasoning == "private reasoning chunk"
        assert win.txt_immersive_response.toPlainText() == "Streamed "

        # Repeated switching during response streaming must not leak text or crash.
        for _ in range(2):
            win._open_conversation(second_conv)
            _pump(app, 20)
            assert win._current_conv_id == second_conv
            assert win._active_bubble is None
            assert win.chat_view._bubbles == []
            assert win.txt_immersive_response.toPlainText() == ""
            assert storage.get_messages(second_conv) == []

            win._open_conversation(first_conv)
            _pump(app, 20)
            assert win._active_bubble is not None
            assert win._active_bubble.raw_text == "Streamed "
            assert win._active_bubble.raw_reasoning == "private reasoning chunk"
            assert win.txt_immersive_response.toPlainText() == "Streamed "
            assert len(win.chat_view._bubbles) == 2

        # Finish in the background while viewing the other session.
        win._open_conversation(second_conv)
        _pump(app, 20)
        client.release_chunks.set()
        assert _wait_until(
            app,
            lambda: not win._generation_in_progress
            and win._worker is not None
            and not win._worker.isRunning()
            and win._active_bubble is None,
        )
        _pump(app, 80)
        assert win._current_conv_id == second_conv
        assert win.chat_view._bubbles == []
        assert win.txt_immersive_response.toPlainText() == ""
        assert win.lbl_immersive_transcript.text() == "Latest input: No prompt yet"
        assert "⏳" not in _conv_item(win, first_conv).text()
        assert "⏳" not in _conv_item(win, second_conv).text()

        first_messages = storage.get_messages(first_conv)
        assert [m.role for m in first_messages] == ["user", "assistant"]
        assert first_messages[0].content == prompt
        assert first_messages[1].content == "Streamed answer"
        assert first_messages[1].reasoning == "private reasoning chunk"
        assert storage.get_messages(second_conv) == []

        # Returning after completion restores the persisted response and reasoning.
        win._open_conversation(first_conv)
        _pump(app, 30)
        assert len(win.chat_view._bubbles) == 2
        restored = win.chat_view._bubbles[1]
        assert restored.raw_text == "Streamed answer"
        assert restored.raw_reasoning == "private reasoning chunk"
        assert not restored.btn_reasoning.isHidden()
        assert restored.txt_reasoning.isHidden()

        win._open_conversation(second_conv)
        _pump(app, 20)
        assert win.chat_view._bubbles == []
        win._open_conversation(first_conv)
        _pump(app, 20)
        assert len(win.chat_view._bubbles) == 2
        assert len(storage.get_messages(first_conv)) == 2
        _close_window(app, win)
    finally:
        client.release_reasoning.set()
        client.release_chunks.set()
        if not win._allow_close:
            win._closing = False
            _close_window(app, win)


def test_cancel_background_generation_keeps_current_session_untouched_and_allows_new_send(
    app, monkeypatch, tmp_path
):
    client = FakeClient()
    win, _, _, _, storage = _make_window(monkeypatch, tmp_path, client=client)
    try:
        win.show()
        _pump(app)
        assert _wait_until(app, lambda: bool(win._models))
        first_conv = win._current_conv_id
        client.block_event = threading.Event()
        client.reasoning = ["cancelled private reasoning"]
        client.chunks = ["Partial", " response"]
        prompt = "Request that will be cancelled in the background"
        win.input_box.setPlainText(prompt)
        win.send_message()
        assert _wait_until(
            app,
            lambda: win._active_bubble is not None
            and win._active_bubble.raw_reasoning == "cancelled private reasoning",
        )

        win.new_conversation()
        _pump(app, 20)
        second_conv = win._current_conv_id
        assert win._active_bubble is None
        assert "⏳" in _conv_item(win, first_conv).text()

        win._on_send_or_stop()
        assert win._stop_event.is_set()
        assert _wait_until(
            app,
            lambda: not win._generation_in_progress
            and win._worker is not None
            and not win._worker.isRunning()
            and win._active_bubble is None,
        )
        _pump(app, 60)
        assert win._current_conv_id == second_conv
        assert win.chat_view._bubbles == []
        assert win.txt_immersive_response.toPlainText() == ""
        assert win.btn_send.text() == "SEND"
        assert "⏳" not in _conv_item(win, first_conv).text()
        assert [m.role for m in storage.get_messages(first_conv)] == ["user"]
        assert storage.get_messages(first_conv)[0].content == prompt
        assert (
            storage._conn.execute(
                "SELECT COUNT(*) FROM message_reasoning WHERE conversation_id = ?",
                (first_conv,),
            ).fetchone()[0]
            == 0
        )

        # The cancelled generation must not block the next request in the current session.
        client.block_event = None
        client.reasoning = []
        client.chunks = ["Second", " answer"]
        before = len(client.stream_calls)
        win.input_box.setPlainText("New prompt after cancellation")
        win.send_message()
        assert _wait_until(
            app,
            lambda: len(client.stream_calls) > before
            and not win._generation_in_progress
            and win._worker is not None
            and not win._worker.isRunning()
            and win._active_bubble is None,
        )
        _pump(app, 60)
        assert storage.get_messages(second_conv)[-1].content == "Second answer"
        _close_window(app, win)
    finally:
        if not win._allow_close:
            win._closing = False
            _close_window(app, win)


def test_delete_active_conversation_cancels_generation_and_discards_result(
    app, monkeypatch, tmp_path
):
    client = FakeClient()
    win, _, _, _, storage = _make_window(monkeypatch, tmp_path, client=client)
    try:
        win.show()
        _pump(app)
        assert _wait_until(app, lambda: bool(win._models))
        first_conv = win._current_conv_id
        win.new_conversation()
        _pump(app, 20)
        surviving_conv = win._current_conv_id
        win._open_conversation(first_conv)
        _pump(app, 20)

        client.block_event = threading.Event()
        client.reasoning = ["reasoning for deleted session"]
        client.chunks = ["Deleted", " response"]
        before = len(client.stream_calls)
        win.input_box.setPlainText("Generate in a session that will be deleted")
        win.send_message()
        assert _wait_until(
            app,
            lambda: len(client.stream_calls) > before
            and win._worker is not None
            and win._worker.isRunning(),
        )
        assert _wait_until(
            app,
            lambda: win._active_bubble is not None
            and win._active_bubble.raw_reasoning == "reasoning for deleted session",
        )

        monkeypatch.setattr(
            mw.QMessageBox, "question", lambda *_args, **_kwargs: mw.QMessageBox.Yes
        )
        win._delete_current_conversation()
        assert win._current_conv_id == surviving_conv
        assert storage.get_conversation(first_conv) is None
        assert storage.get_messages(first_conv) == []
        assert _wait_until(
            app,
            lambda: not win._generation_in_progress
            and win._worker is not None
            and not win._worker.isRunning()
            and win._active_bubble is None,
        )
        _pump(app, 80)
        assert win._current_conv_id == surviving_conv
        assert win.chat_view._bubbles == []
        assert win.txt_immersive_response.toPlainText() == ""
        assert _conv_item(win, first_conv) is None
        assert all(
            "⏳" not in win.conv_list.item(i).text()
            for i in range(win.conv_list.count())
        )
        assert storage.get_messages(first_conv) == []
        assert (
            storage._conn.execute(
                "SELECT COUNT(*) FROM message_reasoning WHERE conversation_id = ?",
                (first_conv,),
            ).fetchone()[0]
            == 0
        )

        client.block_event = None
        client.reasoning = []
        client.chunks = ["Survivor", " answer"]
        before = len(client.stream_calls)
        win.input_box.setPlainText("Surviving session remains usable")
        win.send_message()
        assert _wait_until(
            app,
            lambda: len(client.stream_calls) > before
            and not win._generation_in_progress
            and win._worker is not None
            and not win._worker.isRunning()
            and win._active_bubble is None,
        )
        _pump(app, 60)
        assert storage.get_messages(surviving_conv)[-1].content == "Survivor answer"
        _close_window(app, win)
    finally:
        if not win._allow_close:
            win._closing = False
            _close_window(app, win)


def test_shutdown_during_background_generation_after_switch_is_safe(
    app, monkeypatch, tmp_path
):
    client = FakeClient()
    win, monitor, voice, _, storage = _make_window(
        monkeypatch, tmp_path, client=client
    )
    try:
        win.show()
        _pump(app)
        assert _wait_until(app, lambda: bool(win._models))
        first_conv = win._current_conv_id
        client.block_event = threading.Event()
        client.chunks = ["Shutdown", " response"]
        before = len(client.stream_calls)
        win.input_box.setPlainText("Background request before closing")
        win.send_message()
        assert _wait_until(
            app,
            lambda: len(client.stream_calls) > before
            and win._worker is not None
            and win._worker.isRunning(),
        )
        win.new_conversation()
        _pump(app, 20)
        second_conv = win._current_conv_id
        assert second_conv != first_conv
        assert "⏳" in _conv_item(win, first_conv).text()

        win.close()
        client.block_event.set()
        assert _wait_until(app, lambda: win._allow_close, timeout=3.0)
        _pump(app, 60)
        assert not win._telemetry_timer.isActive()
        assert not win._stream_flush_timer.isActive()
        assert not win._close_poll_timer.isActive()
        assert not win.core_widget._timer.isActive()
        assert monitor.stopped == 1
        assert voice.shutdown_calls >= 1
        assert not (win._worker and win._worker.isRunning())
        check_storage = Storage(tmp_path / "integration.db")
        try:
            assert check_storage.get_messages(second_conv) == []
        finally:
            check_storage.close()
        win.deleteLater()
        app.processEvents()
    finally:
        if not win._allow_close:
            win._closing = False
            _close_window(app, win)


def test_settings_repeated_benchmark_does_not_spawn_duplicate_worker_and_close_cancels(app, monkeypatch):
    class SlowClient(FakeClient):
        def __init__(self):
            super().__init__()
            self.started = threading.Event()
            self.release = threading.Event()

        def stream_chat(self, model_id, messages, *args, stop_event=None, **kwargs):
            self.started.set()
            while not self.release.is_set() and not (stop_event and stop_event.is_set()):
                time.sleep(0.01)
            if False:
                yield ""

    client = SlowClient()
    dialog = SettingsDialog(
        AppConfig(),
        _models(),
        FakeVoice.capabilities,
        get_theme("jarvis"),
        client=client,
    )
    try:
        dialog.cb_benchmark_profiles.setCurrentIndex(0)
        dialog._run_benchmark()
        assert client.started.wait(1.0)
        first = dialog._benchmark_worker
        dialog._run_benchmark()
        assert dialog._benchmark_worker is first
        dialog.reject()
        assert first.cancel_event.is_set()
        client.release.set()
        assert first.wait(1000)
        dialog.deleteLater()
        app.processEvents()
    finally:
        client.release.set()
        dialog.deleteLater()
        app.processEvents()
