from __future__ import annotations

import threading
import time
import socket
import ssl
import importlib
import sys

import numpy as np
import pytest

from PySide6.QtCore import QCoreApplication, QObject

from aster_ai import voice
from aster_ai.ui.main_window import wait_for_approval


def test_voice_signal_bridge_dispatches_on_receiver_thread() -> None:
    app = QCoreApplication.instance() or QCoreApplication([])
    main_thread = threading.get_ident()
    seen: list[tuple[str, int]] = []

    class Receiver(QObject):
        def receive(self, text: str) -> None:
            seen.append((text, threading.get_ident()))

    receiver = Receiver()
    bridge = voice.VoiceSignalBridge()
    bridge.stt_result.connect(receiver.receive)
    worker = threading.Thread(target=lambda: bridge.stt_result.emit("hello"))
    worker.start()
    worker.join()
    limit = time.monotonic() + 1.0
    while not seen and time.monotonic() < limit:
        app.processEvents()
        time.sleep(0.001)
    assert seen == [("hello", main_thread)]


def test_missing_voice_dependencies_report_actionable_error(monkeypatch) -> None:
    monkeypatch.setattr(voice.platform, "system", lambda: "Linux")
    monkeypatch.setattr(voice, "_module_available", lambda name: False)
    engine = voice.VoiceEngine()
    errors: list[str] = []
    assert engine.capabilities.stt_available is False
    assert engine.record_and_transcribe_async(on_error=errors.append) is False
    assert errors and "install_voice.bat" in errors[0]


def test_approval_cancellation_and_timeout_are_denials() -> None:
    approval = threading.Event()
    stopped = threading.Event()
    stopped.set()
    assert wait_for_approval(approval, stopped, timeout_seconds=1) is False
    stopped.clear()
    assert wait_for_approval(approval, stopped, timeout_seconds=0.01, poll_seconds=0.005) is False


def test_voice_shutdown_stops_registered_worker() -> None:
    engine = voice.VoiceEngine()

    def wait_for_cancel() -> None:
        engine._stt_stop.wait(1.0)
        engine._worker_done()

    worker = threading.Thread(target=wait_for_cancel, name="test-voice-worker")
    engine._track_worker(worker)
    worker.start()
    assert engine.shutdown(timeout=0.2) is True
    assert not worker.is_alive()


def test_stt_does_not_download_missing_whisper_model(monkeypatch) -> None:
    engine = voice.VoiceEngine()
    engine.capabilities = voice.VoiceCapabilities(True, "test", True, "test", "")
    monkeypatch.setattr(engine, "whisper_cache_path", lambda model_size: None)
    errors: list[str] = []
    assert engine.record_and_transcribe_async(model_size="tiny", on_error=errors.append) is False
    assert errors and "not cached" in errors[0]


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (socket.gaierror("name resolution failed"), "DNS resolution failed"),
        (ssl.SSLCertVerificationError("certificate verify failed"), "TLS/SSL verification failed"),
        (TimeoutError("read timed out"), "connection timed out"),
        (type("ProxyError", (OSError,), {})("proxy refused connection"), "proxy connection failed"),
        (type("RepositoryNotFoundError", (RuntimeError,), {})("404"), "Hugging Face repository or access error"),
    ],
)
def test_whisper_download_diagnostics_classify_network_failures(error, expected) -> None:
    assert voice.VoiceEngine._download_failure_kind(error) == expected


def test_explicit_whisper_download_retries_and_reports_progress(tmp_path, monkeypatch) -> None:
    model_dir = tmp_path / "tiny"
    model_dir.mkdir()
    (model_dir / "model.bin").write_bytes(b"weights")
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    (model_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    attempts: list[dict] = []

    class FakeHub:
        @staticmethod
        def snapshot_download(**kwargs):
            attempts.append(kwargs)
            if len(attempts) == 1:
                raise socket.gaierror("temporary DNS failure")
            # pythonw.exe has no stderr stream; ensure the progress adapter remains usable.
            bar = kwargs["tqdm_class"](total=10, desc="model.bin")
            bar.update(4)
            bar.close()
            return str(model_dir)

    original_import = importlib.import_module
    monkeypatch.setattr(voice.importlib, "import_module", lambda name: FakeHub if name == "huggingface_hub" else original_import(name))
    monkeypatch.setattr(voice.time, "sleep", lambda _delay: None)
    monkeypatch.setattr(sys, "stderr", None)
    progress: list[tuple[int, int | None, str]] = []
    engine = voice.VoiceEngine()
    result = engine.download_whisper_model("tiny", progress_cb=lambda *args: progress.append(args), max_attempts=2)
    assert result == model_dir
    assert len(attempts) == 2
    assert all(item["local_files_only"] is False for item in attempts)
    assert all("tqdm_class" in item for item in attempts)
    assert any("Attempt 2" in item[2] for item in progress)
    assert (4, 10, "model.bin") in progress


def test_whisper_download_preserves_actual_exception_in_diagnostic(monkeypatch) -> None:
    class FakeHub:
        @staticmethod
        def snapshot_download(**kwargs):
            raise socket.gaierror("no such host huggingface.co")

    original_import = importlib.import_module
    monkeypatch.setattr(voice.importlib, "import_module", lambda name: FakeHub if name == "huggingface_hub" else original_import(name))
    engine = voice.VoiceEngine()
    with pytest.raises(voice.WhisperDownloadError, match="DNS resolution failed.*no such host huggingface.co"):
        engine.download_whisper_model("tiny", max_attempts=1)


def test_imported_model_folder_is_verified_and_selected(tmp_path) -> None:
    model_dir = tmp_path / "manual-model"
    model_dir.mkdir()
    (model_dir / "model.bin").write_bytes(b"weights")
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    (model_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    engine = voice.VoiceEngine()
    engine.set_model_paths({"tiny": str(model_dir)})
    assert engine.whisper_cache_path("tiny") == model_dir.resolve()
    with pytest.raises(ValueError, match="missing model.bin"):
        voice.VoiceEngine.validate_model_folder(tmp_path)


def test_verified_local_whisper_runs_without_hub_access(tmp_path, monkeypatch) -> None:
    model_dir = tmp_path / "offline-model"
    model_dir.mkdir()
    (model_dir / "model.bin").write_bytes(b"weights")
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    (model_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    transcript_ready = threading.Event()
    transcripts: list[str] = []

    class FakeInputStream:
        def __init__(self, **kwargs):
            self.callback = kwargs["callback"]

        def __enter__(self):
            self.callback(np.full((80, 1), 0.05, dtype=np.float32), 80, None, None)
            return self

        def __exit__(self, *_args):
            return False

    class FakeSegment:
        text = "cached model works offline"

    class FakeWhisperModel:
        def __init__(self, path, device, compute_type, local_files_only):
            assert path == str(model_dir.resolve())
            assert device == "cpu" and compute_type == "int8"
            assert local_files_only is True

        def transcribe(self, audio, vad_filter):
            assert len(audio) == 80 and vad_filter is True
            return [FakeSegment()], None

    class FakeSoundDevice:
        InputStream = FakeInputStream
        default = type("Default", (), {"device": (0, 0)})()

        @staticmethod
        def query_devices():
            return [{"name": "Fake microphone", "max_input_channels": 1, "default_samplerate": 16000}]

        @staticmethod
        def check_input_settings(**kwargs):
            return None

    class FakeFasterWhisper:
        WhisperModel = FakeWhisperModel

    original_import = importlib.import_module

    def offline_import(name):
        if name == "sounddevice":
            return FakeSoundDevice
        if name == "faster_whisper":
            return FakeFasterWhisper
        if name == "huggingface_hub":
            raise AssertionError("offline transcription must not access Hugging Face")
        return original_import(name)

    monkeypatch.setattr(voice.importlib, "import_module", offline_import)
    engine = voice.VoiceEngine()
    engine.capabilities = voice.VoiceCapabilities(True, "test", True, "test", "")
    engine.set_model_paths({"tiny": str(model_dir)})
    assert engine.record_and_transcribe_async(
        model_size="tiny",
        max_seconds=1,
        on_result=lambda text: (transcripts.append(text), transcript_ready.set()),
    ) is True
    assert transcript_ready.wait(2.0)
    assert transcripts == ["cached model works offline"]
    assert engine.shutdown(timeout=0.2) is True


def test_empty_microphone_recording_is_an_actionable_failure(monkeypatch) -> None:
    class EmptyInputStream:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    class FakeSoundDevice:
        InputStream = EmptyInputStream
        default = type("Default", (), {"device": (0, 0)})()

        @staticmethod
        def query_devices():
            return [{"name": "Silent test microphone", "max_input_channels": 1, "default_samplerate": 16000}]

        @staticmethod
        def check_input_settings(**kwargs):
            return None

    original_import = importlib.import_module
    monkeypatch.setattr(voice.importlib, "import_module", lambda name: FakeSoundDevice if name == "sounddevice" else original_import(name))
    with pytest.raises(voice.VoiceOperationError, match="captured zero samples"):
        voice.VoiceEngine().capture_microphone(duration_seconds=0.05)


def test_existing_microphone_callback_publishes_only_rms_peak_and_resets_after_capture(monkeypatch) -> None:
    levels = []
    sample = np.asarray([[.1], [-.1], [.2], [-.2]], dtype=np.float32)

    class FakeInputStream:
        def __init__(self, **kwargs): self.callback=kwargs["callback"]
        def __enter__(self):
            self.callback(sample, len(sample), None, None)
            return self
        def __exit__(self, *_args): return False

    class FakeSoundDevice:
        InputStream=FakeInputStream
        default=type("Default", (), {"device": (0, 0)})()
        @staticmethod
        def query_devices(): return [{"name":"Amplitude test mic", "max_input_channels":1, "default_samplerate":16000}]
        @staticmethod
        def check_input_settings(**_kwargs): return None

    original_import=importlib.import_module
    monkeypatch.setattr(voice.importlib, "import_module", lambda name: FakeSoundDevice if name == "sounddevice" else original_import(name))
    engine=voice.VoiceEngine()
    engine.capture_microphone(duration_seconds=.05, on_level=lambda _level: levels.append(engine.get_audio_amplitude()))
    assert levels and levels[0][0] == pytest.approx(np.sqrt(np.mean(sample*sample)))
    assert levels[0][1] == pytest.approx(.2)
    assert engine.get_audio_amplitude() == (0.0, 0.0)


def test_audio_mailbox_clamps_clipping_and_sapi_playback_amplitude_is_unavailable() -> None:
    engine=voice.VoiceEngine()
    engine.publish_audio_amplitude(2.0, 4.0)
    assert engine.get_audio_amplitude() == (1.0, 1.0)
    engine.publish_audio_amplitude(float("nan"), float("inf"))
    assert engine.get_audio_amplitude() == (0.0, 0.0)
    engine.reset_audio_amplitude()
    assert engine.get_audio_amplitude() == (0.0, 0.0)
    assert engine.playback_amplitude_available is False


def test_missing_microphone_clears_amplitude_mailbox(monkeypatch) -> None:
    class NoInputDevice:
        default=type("Default", (), {"device": (-1, -1)})()
        @staticmethod
        def query_devices(): return []

    original_import=importlib.import_module
    monkeypatch.setattr(voice.importlib, "import_module", lambda name: NoInputDevice if name == "sounddevice" else original_import(name))
    engine=voice.VoiceEngine()
    engine.publish_audio_amplitude(.8, .9)
    with pytest.raises(voice.VoiceOperationError, match="No microphone input device"):
        engine.capture_microphone(duration_seconds=.05)
    assert engine.get_audio_amplitude() == (0.0, 0.0)
    engine.publish_audio_amplitude(.7, .8)
    engine.cancel_voice_operation()
    assert engine.get_audio_amplitude() == (0.0, 0.0)


def test_amplitude_mailbox_keeps_only_latest_thread_safe_pair() -> None:
    engine=voice.VoiceEngine()
    worker=threading.Thread(target=lambda: [engine.publish_audio_amplitude(i/1000, i/500) for i in range(1, 1001)])
    worker.start(); worker.join()
    assert engine.get_audio_amplitude() == (1.0, 1.0)


def test_empty_transcription_is_returned_as_empty_not_dropped(monkeypatch) -> None:
    class EmptyWhisper:
        def transcribe(self, audio, vad_filter):
            return iter(()), type("Info", (), {"language": "en"})()

    engine = voice.VoiceEngine()
    engine._whisper_model = EmptyWhisper()
    engine._whisper_model_size = "tiny"
    engine._whisper_model_path = "offline"
    monkeypatch.setattr(engine, "whisper_cache_path", lambda *_args: __import__("pathlib").Path("offline"))
    result = engine.transcribe_audio(np.ones(160, dtype=np.float32), 16000, model_size="tiny", vad_filter=False)
    assert result["text"] == ""
    assert result["metrics"]["segment_count"] == 0
    assert result["metrics"]["vad_filter"] is False


def test_worker_exception_and_empty_result_reach_terminal_state_and_recover(monkeypatch) -> None:
    engine = voice.VoiceEngine()
    engine.capabilities = voice.VoiceCapabilities(True, "test", True, "test", "")
    monkeypatch.setattr(engine, "whisper_cache_path", lambda *_args: __import__("pathlib").Path("offline"))
    monkeypatch.setattr(engine, "capture_microphone", lambda *args, **kwargs: (
        np.ones((160, 1), dtype=np.float32), 16000, 1, {"device_name": "Fake", "device_id": 0}
    ))
    terminals: list[tuple[str, str]] = []
    errors: list[str] = []
    finished = threading.Event()
    monkeypatch.setattr(engine, "transcribe_audio", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("fake worker error")))
    assert engine.record_and_transcribe_async(on_error=errors.append, on_terminal=lambda *args: (terminals.append(args), finished.set()))
    assert finished.wait(1.0)
    assert terminals[-1][0] == "error"
    assert "fake worker error" in errors[-1]

    finished.clear()
    terminals.clear()
    monkeypatch.setattr(engine, "transcribe_audio", lambda *args, **kwargs: {"text": "", "metrics": {}})
    assert engine.record_and_transcribe_async(on_terminal=lambda *args: (terminals.append(args), finished.set()))
    assert finished.wait(1.0)
    assert terminals[-1][0] == "empty"
    assert engine.shutdown(timeout=0.2)


def test_transcription_cancellation_waits_for_native_call_then_reports_cancelled(monkeypatch) -> None:
    cancel = threading.Event()

    class SlowWhisper:
        def transcribe(self, audio, vad_filter):
            cancel.set()  # Simulates cancellation arriving while the native call is in flight.
            return iter([type("Segment", (), {"text": "must not be delivered"})()]), None

    engine = voice.VoiceEngine()
    engine._whisper_model = SlowWhisper()
    engine._whisper_model_size = "tiny"
    engine._whisper_model_path = "offline"
    monkeypatch.setattr(engine, "whisper_cache_path", lambda *_args: __import__("pathlib").Path("offline"))
    with pytest.raises(voice.VoiceOperationCancelled, match="native Whisper returned"):
        engine.transcribe_audio(np.ones(160, dtype=np.float32), 16000, model_size="tiny", cancel_event=cancel)
