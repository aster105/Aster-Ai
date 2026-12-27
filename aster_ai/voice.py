"""Offline voice I/O with explicit Whisper caching and Qt-safe event forwarding."""

from __future__ import annotations

import io
import importlib
import logging
import math
import os
import platform
import socket
import ssl
import json
import subprocess
import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import urlparse

from PySide6.QtCore import QObject, Signal

logger = logging.getLogger(__name__)

WHISPER_REPOSITORIES = {
    "tiny": "Systran/faster-whisper-tiny",
    "base": "Systran/faster-whisper-base",
}


class WhisperDownloadError(RuntimeError):
    """A Hugging Face download failure with its original actionable details."""


class VoiceOperationError(RuntimeError):
    """A capture, model-load, or transcription operation failed with useful context."""


class VoiceOperationCancelled(VoiceOperationError):
    """Cancellation completed after the current native operation returned."""


class VoiceSignalBridge(QObject):
    """Queued Qt signals for voice events produced by non-GUI threads."""

    stt_level = Signal(float)
    stt_result = Signal(str)
    stt_error = Signal(str)
    stt_stage = Signal(str)
    stt_metrics = Signal(object)
    stt_terminal = Signal(str, str)
    tts_started = Signal()
    tts_finished = Signal()
    tts_error = Signal(str)


@dataclass
class VoiceCapabilities:
    """Runtime detection of optional offline speech backends."""

    tts_available: bool
    tts_backend: str
    stt_available: bool
    stt_backend: str
    stt_note: str


def _module_available(name: str) -> bool:
    try:
        importlib.import_module(name)
        return True
    except (ImportError, OSError):
        return False


def detect_voice_capabilities() -> VoiceCapabilities:
    is_windows = platform.system() == "Windows"
    tts_ok = is_windows or _module_available("pyttsx3")
    tts_backend = "Windows SAPI (probe required)" if is_windows else (
        "pyttsx3 (Offline)" if tts_ok else "Unavailable"
    )
    has_sd = _module_available("sounddevice")
    has_whisper = _module_available("faster_whisper")
    if has_sd and has_whisper:
        return VoiceCapabilities(tts_ok, tts_backend, True,
                                 "sounddevice + faster-whisper (CPU INT8)",
                                 "Ready; Whisper model must be present in the local cache.")
    missing = [name for name, ok in (("sounddevice", has_sd), ("faster-whisper", has_whisper)) if not ok]
    return VoiceCapabilities(
        tts_ok, tts_backend, False, "Not Installed",
        f"Optional offline STT packages missing: {', '.join(missing)}. "
        "Run install_voice.bat, then restart ASTER AI.",
    )


class VoiceEngine:
    """Thread-safe offline TTS/STT; STT never downloads models implicitly."""

    # The current SAPI/pyttsx3 paths expose completion only, not actual output level.
    playback_amplitude_available = False

    def __init__(self) -> None:
        self.capabilities = detect_voice_capabilities()
        self._tts_proc: Optional[subprocess.Popen] = None
        self._tts_lock = threading.Lock()
        self._stt_stop = threading.Event()
        self._workers_lock = threading.Lock()
        self._workers: set[threading.Thread] = set()
        self._stt_worker: Optional[threading.Thread] = None
        self._whisper_model = None
        self._whisper_model_size = ""
        self._whisper_model_path = ""
        self._whisper_lock = threading.Lock()
        self._custom_model_paths: dict[str, Path] = {}
        self._recording_stop = threading.Event()
        self._stt_cancel = threading.Event()
        self._audio_level_lock = threading.Lock()
        self._audio_rms = 0.0
        self._audio_peak = 0.0

    def publish_audio_amplitude(self, rms: float, peak: float) -> None:
        """Publish only the latest microphone levels; this never retains sample buffers."""
        try:
            rms, peak = float(rms), float(peak)
        except (TypeError, ValueError):
            rms = peak = 0.0
        if not (math.isfinite(rms) and math.isfinite(peak)):
            rms = peak = 0.0
        rms, peak = max(0.0, min(1.0, rms)), max(0.0, min(1.0, peak))
        with self._audio_level_lock:
            self._audio_rms, self._audio_peak = rms, peak

    def get_audio_amplitude(self) -> tuple[float, float]:
        """Return the latest bounded RMS/peak pair (raw audio is not retained)."""
        with self._audio_level_lock:
            return self._audio_rms, self._audio_peak

    def reset_audio_amplitude(self) -> None:
        self.publish_audio_amplitude(0.0, 0.0)

    def set_model_paths(self, paths: dict[str, str]) -> None:
        self._custom_model_paths = {
            size: Path(path).expanduser().resolve()
            for size, path in paths.items()
            if size in WHISPER_REPOSITORIES and path
        }

    @staticmethod
    def validate_model_folder(folder: str | Path) -> Path:
        path = Path(folder).expanduser().resolve()
        if not path.is_dir():
            raise ValueError(f"Model folder does not exist: {path}")
        missing = [name for name in ("model.bin", "config.json") if not (path / name).is_file()]
        if not (path / "tokenizer.json").is_file():
            missing.append("tokenizer.json (required to prevent a hidden tokenizer download)")
        incompatible = [name for name in ("pytorch_model.bin", "model.safetensors", "model.gguf") if (path / name).exists()]
        if incompatible and not (path / "model.bin").is_file():
            missing.append("CTranslate2 model.bin (PyTorch/GGUF files are not compatible)")
        if missing:
            raise ValueError(
                f"This is not a complete Faster Whisper model folder; missing {', '.join(missing)}: {path}"
            )
        try:
            config = json.loads((path / "config.json").read_text(encoding="utf-8"))
            tokenizer = json.loads((path / "tokenizer.json").read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Model config/tokenizer JSON is invalid: {exc}") from exc
        if not isinstance(config, dict) or not isinstance(tokenizer, dict):
            raise ValueError("Model config.json and tokenizer.json must contain JSON objects.")
        return path

    @staticmethod
    def input_device_details(device_name: str | None = None) -> dict[str, object]:
        sd = importlib.import_module("sounddevice")
        devices = sd.query_devices()
        selected_id = None
        selected = None
        if device_name:
            for index, device in enumerate(devices):
                if str(device.get("name", "")) == device_name and int(device.get("max_input_channels", 0)) > 0:
                    selected_id, selected = index, device
                    break
            if selected is None:
                raise VoiceOperationError(f"Selected microphone '{device_name}' is not available.")
        else:
            try:
                default_input = sd.default.device[0]
                if default_input is not None and int(default_input) >= 0:
                    selected_id = int(default_input)
                    selected = devices[selected_id]
            except Exception:
                selected = None
            if selected is None:
                for index, device in enumerate(devices):
                    if int(device.get("max_input_channels", 0)) > 0:
                        selected_id, selected = index, device
                        break
        if selected is None:
            raise VoiceOperationError("No microphone input device is available. Check Windows privacy settings and device selection.")
        channels = min(1, int(selected.get("max_input_channels", 0)))
        sample_rate = int(round(float(selected.get("default_samplerate") or 16000)))
        return {
            "device_name": str(selected.get("name", "Unknown input")),
            "device_id": selected_id,
            "sample_rate": sample_rate,
            "channels": channels,
        }

    @staticmethod
    def prepare_audio(audio, sample_rate: int, channels: int = 1):
        import numpy as np
        arr = np.asarray(audio, dtype=np.float32)
        if arr.size == 0:
            raise VoiceOperationError("Recording contains no audio samples.")
        if arr.ndim > 1:
            arr = arr.mean(axis=1) if arr.shape[1] > 1 else arr[:, 0]
        arr = np.nan_to_num(arr, copy=False)
        if sample_rate <= 0:
            raise VoiceOperationError(f"Invalid audio sample rate: {sample_rate} Hz.")
        if sample_rate != 16000:
            duration = len(arr) / sample_rate
            target_count = max(1, int(round(duration * 16000)))
            arr = np.interp(
                np.linspace(0.0, max(0, len(arr) - 1), target_count),
                np.arange(len(arr)),
                arr,
            ).astype(np.float32)
        return np.ascontiguousarray(arr, dtype=np.float32)

    def capture_microphone(
        self,
        device_name: str | None = None,
        duration_seconds: float = 12.0,
        stop_event: threading.Event | None = None,
        cancel_event: threading.Event | None = None,
        on_level: Optional[Callable[[float], None]] = None,
        on_metrics: Optional[Callable[[dict], None]] = None,
    ):
        import numpy as np
        self.reset_audio_amplitude()
        sd = importlib.import_module("sounddevice")
        details = self.input_device_details(device_name)
        sample_rate = int(details["sample_rate"])
        channels = int(details["channels"])
        chunks = []
        sample_count = 0
        started = time.monotonic()
        last_level_emit = 0.0
        last_metrics_emit = 0.0

        def update_metrics(force=False):
            nonlocal last_metrics_emit
            now = time.monotonic()
            if not force and now - last_metrics_emit < .25:
                return
            last_metrics_emit = now
            if on_metrics:
                on_metrics({
                    **details,
                    "sample_count": sample_count,
                    "duration_seconds": sample_count / sample_rate,
                })

        def callback(indata, frames, time_info, status):
            nonlocal sample_count, last_level_emit
            chunks.append(indata.copy())
            sample_count += int(frames)
            # Compute only two scalar levels from this callback block. The mailbox
            # replaces its previous values, so UI polling cannot accumulate events.
            try:
                rms = float(np.sqrt(np.mean(indata * indata))) if indata.size else 0.0
                peak = float(np.max(np.abs(indata))) if indata.size else 0.0
                self.publish_audio_amplitude(rms, peak)
                now = time.monotonic()
                if on_level and now - last_level_emit >= .05:
                    last_level_emit = now
                    on_level(min(1.0, rms * 10.0))
            except Exception:
                self.reset_audio_amplitude()
                logger.debug("Microphone amplitude calculation failed", exc_info=True)
            update_metrics()

        try:
            sd.check_input_settings(device=details["device_id"], samplerate=sample_rate,
                                    channels=channels, dtype="float32")
            with sd.InputStream(device=details["device_id"], samplerate=sample_rate,
                                channels=channels, dtype="float32", callback=callback):
                while time.monotonic() - started < max(0.05, duration_seconds):
                    if cancel_event and cancel_event.is_set():
                        raise VoiceOperationCancelled("Microphone operation cancelled.")
                    if stop_event and stop_event.wait(0.05):
                        break
                    if not stop_event:
                        time.sleep(0.05)
            if cancel_event and cancel_event.is_set():
                raise VoiceOperationCancelled("Microphone operation cancelled.")
            if not chunks:
                raise VoiceOperationError("Microphone opened but captured zero samples. Check mute and input permissions.")
            audio = np.concatenate(chunks, axis=0)
            update_metrics(force=True)
            return audio, sample_rate, channels, details
        except (VoiceOperationError, VoiceOperationCancelled):
            raise
        except Exception as exc:
            raise VoiceOperationError(
                f"Microphone capture failed on {details['device_name']} (device {details['device_id']}, "
                f"{sample_rate} Hz, {channels} channel): {type(exc).__name__}: {exc}"
            ) from exc
        finally:
            self.reset_audio_amplitude()

    def validate_and_load_model(
        self,
        model_size: str,
        custom_path: str | Path | None = None,
        cancel_event: threading.Event | None = None,
        on_stage: Optional[Callable[[str], None]] = None,
        on_metrics: Optional[Callable[[dict], None]] = None,
    ) -> dict:
        path = self.whisper_cache_path(model_size, custom_path)
        if path is None:
            raise VoiceOperationError(
                f"Whisper {model_size.title()} model folder is unavailable or invalid. "
                "Import a complete CTranslate2 folder with model.bin, config.json, and tokenizer.json."
            )
        result = self._load_whisper_model(model_size, path, on_stage, on_metrics)
        if cancel_event and cancel_event.is_set():
            raise VoiceOperationCancelled("Cancellation requested; local model load returned and operation was stopped.")
        return result

    def _load_whisper_model(self, model_size: str, path: Path,
                            on_stage: Optional[Callable[[str], None]] = None,
                            on_metrics: Optional[Callable[[dict], None]] = None):
        with self._whisper_lock:
            if (self._whisper_model is not None and self._whisper_model_size == model_size
                    and self._whisper_model_path == str(path)):
                return {"model_path": str(path), "model_status": "loaded (cached in process)", "load_seconds": 0.0}
            folder = self.validate_model_folder(path)
            if on_stage:
                on_stage("Loading Whisper")
            started = time.monotonic()
            try:
                whisper = importlib.import_module("faster_whisper")
                model = whisper.WhisperModel(
                    str(folder), device="cpu", compute_type="int8", local_files_only=True
                )
            except Exception as exc:
                raise VoiceOperationError(
                    f"Local Faster Whisper load failed for {folder}. Expected a CTranslate2 model "
                    f"(model.bin + config.json + tokenizer.json), CPU INT8. {type(exc).__name__}: {exc}"
                ) from exc
            elapsed = time.monotonic() - started
            self._whisper_model = model
            self._whisper_model_size = model_size
            self._whisper_model_path = str(folder)
            result = {"model_path": str(folder), "model_status": "loaded (CPU INT8)", "load_seconds": elapsed}
            if on_metrics:
                on_metrics(result)
            return result

    def transcribe_audio(
        self,
        audio,
        sample_rate: int,
        channels: int = 1,
        model_size: str = "tiny",
        vad_filter: bool = True,
        cancel_event: threading.Event | None = None,
        on_stage: Optional[Callable[[str], None]] = None,
        on_metrics: Optional[Callable[[dict], None]] = None,
    ) -> dict:
        if on_stage:
            on_stage("Preparing audio")
        raw_count = int(getattr(audio, "size", len(audio) if audio is not None else 0))
        prepared = self.prepare_audio(audio, sample_rate, channels)
        metrics = {"input_sample_rate": sample_rate, "input_channels": channels,
                   "input_sample_count": raw_count, "prepared_sample_rate": 16000,
                   "prepared_sample_count": len(prepared), "model_status": "not loaded"}
        if on_metrics:
            on_metrics(metrics)
        if cancel_event and cancel_event.is_set():
            raise VoiceOperationCancelled("Transcription cancelled before model load.")
        path = self.whisper_cache_path(model_size)
        if path is None:
            raise VoiceOperationError(f"Whisper {model_size.title()} folder failed local validation; no network download was attempted.")
        load = self._load_whisper_model(model_size, path, on_stage, on_metrics)
        metrics.update(load)
        if cancel_event and cancel_event.is_set():
            raise VoiceOperationCancelled("Transcription cancelled before native inference started.")
        if on_stage:
            on_stage("Transcribing")
        started = time.monotonic()
        try:
            segments, info = self._whisper_model.transcribe(prepared, vad_filter=vad_filter)
            pieces = []
            for segment in segments:
                if cancel_event and cancel_event.is_set():
                    raise VoiceOperationCancelled(
                        "Cancellation requested; native Whisper returned and transcription was stopped."
                    )
                pieces.append(str(segment.text).strip())
            if cancel_event and cancel_event.is_set():
                raise VoiceOperationCancelled(
                    "Cancellation requested; native Whisper returned and transcription was stopped."
                )
            text = " ".join(piece for piece in pieces if piece).strip()
        except VoiceOperationCancelled:
            raise
        except Exception as exc:
            raise VoiceOperationError(f"Whisper transcription failed: {type(exc).__name__}: {exc}") from exc
        metrics.update({"transcription_seconds": time.monotonic() - started,
                        "raw_text": text, "vad_filter": vad_filter,
                        "segment_count": len(pieces),
                        "language": getattr(info, "language", "unknown")})
        if on_metrics:
            on_metrics(metrics)
        return {"text": text, "metrics": metrics}

    @staticmethod
    def read_wav_file(file_path: str | Path):
        import numpy as np
        path = Path(file_path)
        try:
            with wave.open(str(path), "rb") as wav:
                channels = wav.getnchannels()
                sample_rate = wav.getframerate()
                width = wav.getsampwidth()
                frames = wav.readframes(wav.getnframes())
                if wav.getcomptype() != "NONE":
                    raise VoiceOperationError("Compressed WAV is unsupported; use PCM WAV audio.")
        except (OSError, wave.Error) as exc:
            raise VoiceOperationError(f"Could not read WAV file {path}: {type(exc).__name__}: {exc}") from exc
        if width == 1:
            audio = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif width == 2:
            audio = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
        elif width == 3:
            raw = np.frombuffer(frames, dtype=np.uint8).reshape(-1, 3)
            values = raw[:, 0].astype(np.int32) | (raw[:, 1].astype(np.int32) << 8) | (raw[:, 2].astype(np.int32) << 16)
            values = np.where(values & 0x800000, values - 0x1000000, values)
            audio = values.astype(np.float32) / 8388608.0
        elif width == 4:
            audio = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
        else:
            raise VoiceOperationError(f"Unsupported WAV sample width: {width * 8}-bit PCM.")
        if channels > 1:
            audio = audio.reshape(-1, channels)
        return audio, sample_rate, channels

    @staticmethod
    def _download_failure_kind(exc: BaseException) -> str:
        chain: list[BaseException] = []
        current: BaseException | None = exc
        while current is not None and current not in chain:
            chain.append(current)
            current = current.__cause__ or current.__context__
        names = " ".join(type(item).__name__ for item in chain).lower()
        details = " ".join(str(item) for item in chain).lower()
        combined = names + " " + details
        if any(isinstance(item, socket.gaierror) for item in chain) or any(
            marker in combined for marker in ("nameresolutionerror", "getaddrinfo", "name or service not known", "temporary failure in name resolution")
        ):
            return "DNS resolution failed"
        if any(isinstance(item, ssl.SSLError) for item in chain) or any(
            marker in combined for marker in ("sslerror", "certificate_verify_failed", "certificate verify failed", "tls")
        ):
            return "TLS/SSL verification failed"
        if any(marker in names for marker in ("proxyerror", "proxyschemeunknown")) or "proxy" in details:
            return "proxy connection failed"
        if any(marker in names for marker in ("timeout", "timedout")) or "timed out" in details:
            return "connection timed out"
        if any(marker in names for marker in ("repositorynotfound", "revisionnotfound", "huggingfacehubhttp")):
            return "Hugging Face repository or access error"
        if any(marker in names for marker in ("connectionerror", "connecterror", "networkerror")):
            return "connection failed"
        return "Hugging Face download failed"

    @staticmethod
    def _exception_chain_text(exc: BaseException) -> str:
        items: list[str] = []
        seen_ids: set[int] = set()
        current: BaseException | None = exc
        while current is not None and id(current) not in seen_ids:
            seen_ids.add(id(current))
            items.append(f"{type(current).__name__}: {current}")
            current = current.__cause__ or current.__context__
        return " <- ".join(items)

    def dependency_diagnostics(self) -> dict[str, str]:
        details: dict[str, str] = {}
        for module, package in (("sounddevice", "sounddevice"),
                                ("faster_whisper", "faster-whisper"),
                                ("huggingface_hub", "huggingface-hub")):
            try:
                imported = importlib.import_module(module)
                details[package] = f"available ({getattr(imported, '__version__', 'version unknown')})"
            except (ImportError, OSError) as exc:
                details[package] = f"missing or unloadable ({exc})"
        details["TTS"] = self.capabilities.tts_backend
        details["HF_HUB_OFFLINE"] = "enabled (downloads are disabled by environment)" if os.environ.get("HF_HUB_OFFLINE", "").lower() in {"1", "true", "yes", "on"} else "not enabled"
        endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
        details["Hugging Face endpoint host"] = urlparse(endpoint).hostname or "invalid endpoint"
        details["Proxy environment"] = "configured" if any(
            os.environ.get(key) for key in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy")
        ) else "not configured"
        details["TLS certificate override"] = ", ".join(
            key for key in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE") if os.environ.get(key)
        ) or "system defaults"
        return details

    @staticmethod
    def _repo_for(model_size: str) -> str:
        try:
            return WHISPER_REPOSITORIES[model_size.lower()]
        except KeyError as exc:
            raise ValueError("Choose Whisper Tiny or Base.") from exc

    def whisper_cache_path(self, model_size: str, custom_path: str | Path | None = None) -> Optional[Path]:
        """Return a verified local Hugging Face snapshot, or None without network access."""
        configured = custom_path or self._custom_model_paths.get(model_size.lower())
        if configured:
            try:
                return self.validate_model_folder(configured)
            except (OSError, ValueError):
                return None
        repo_id = self._repo_for(model_size)
        try:
            hub = importlib.import_module("huggingface_hub")
        except ImportError:
            return None
        try:
            path = hub.snapshot_download(repo_id=repo_id, local_files_only=True)
        except Exception:
            return None
        candidate = Path(path)
        try:
            return self.validate_model_folder(candidate)
        except (OSError, ValueError):
            return None

    def download_whisper_model(
        self,
        model_size: str,
        progress_cb: Optional[Callable[[int, int | None, str], None]] = None,
        max_attempts: int = 3,
    ) -> Path:
        """Explicitly download/cache Tiny or Base; this is the only network-capable STT path."""
        repo_id = self._repo_for(model_size)
        try:
            hub = importlib.import_module("huggingface_hub")
        except ImportError as exc:
            raise RuntimeError("Install voice dependencies first (install_voice.bat).") from exc
        try:
            from tqdm.auto import tqdm
        except ImportError as exc:
            raise RuntimeError("Download progress support is unavailable. Run install_voice.bat to repair the voice environment.") from exc

        report = progress_cb or (lambda completed, total, file_name: None)

        class ProgressBar(tqdm):
            def __init__(self, *args, **kwargs):
                # pythonw.exe intentionally has sys.stderr=None. Hugging Face's
                # thread_map still constructs tqdm, so give it a quiet valid sink.
                kwargs["file"] = io.StringIO()
                kwargs["disable"] = False
                super().__init__(*args, **kwargs)

            def update(self, amount=1):
                result = super().update(amount)
                total = int(self.total) if self.total is not None else None
                report(int(self.n), total, str(self.desc or "Whisper model files"))
                return result

        last_error: Exception | None = None
        attempts = max(1, int(max_attempts))
        for attempt in range(1, attempts + 1):
            try:
                report(0, None, f"Attempt {attempt} of {attempts}: contacting Hugging Face")
                path = Path(hub.snapshot_download(
                    repo_id=repo_id,
                    local_files_only=False,
                    tqdm_class=ProgressBar,
                    max_workers=4,
                ))
                break
            except Exception as exc:
                last_error = exc
                report(0, None, f"Attempt {attempt} failed: {self._download_failure_kind(exc)}")
                if attempt < attempts:
                    # snapshot_download resumes cached partial files on the next attempt.
                    time.sleep(min(2 ** (attempt - 1), 4))
        else:
            assert last_error is not None
            category = self._download_failure_kind(last_error)
            raise WhisperDownloadError(
                f"{category}. {self._exception_chain_text(last_error)} "
                f"(attempted {attempts} time(s); press Download Whisper Model to retry)."
            ) from last_error
        try:
            return self.validate_model_folder(path)
        except (OSError, ValueError) as exc:
            raise WhisperDownloadError(
                f"Hugging Face returned an incomplete Whisper {model_size.title()} snapshot: {exc}"
            ) from exc

    @staticmethod
    def list_input_devices() -> list[tuple[str, str]]:
        """Return (stable display name, diagnostic label) for usable input devices."""
        try:
            sd = importlib.import_module("sounddevice")
        except (ImportError, OSError):
            return []
        results = []
        try:
            for index, device in enumerate(sd.query_devices()):
                if int(device.get("max_input_channels", 0)) > 0:
                    name = str(device.get("name", f"Input {index}"))
                    results.append((name, f"{name} (device {index})"))
        except Exception:
            logger.exception("Could not enumerate microphone devices")
        return results

    @staticmethod
    def _resolve_device(device_name: str | None):
        if not device_name:
            return None
        sd = importlib.import_module("sounddevice")
        for index, device in enumerate(sd.query_devices()):
            if str(device.get("name", "")) == device_name and int(device.get("max_input_channels", 0)) > 0:
                return index
        raise RuntimeError(f"Microphone '{device_name}' is no longer available. Select another device.")

    def test_microphone(self, device_name: str | None = None,
                        on_level: Optional[Callable[[float], None]] = None,
                        on_metrics: Optional[Callable[[dict], None]] = None,
                        cancel_event: threading.Event | None = None) -> str:
        """Capture a short in-memory sample and report sample count and signal level."""
        try:
            audio, sample_rate, channels, details = self.capture_microphone(
                device_name, duration_seconds=1.0, cancel_event=cancel_event,
                on_level=on_level, on_metrics=on_metrics
            )
            import numpy as np
            rms = float(np.sqrt(np.mean(np.square(audio))))
            count = int(audio.shape[0])
            if rms < 0.0005:
                return (f"Microphone opened: {details['device_name']} (device {details['device_id']}), "
                        f"{sample_rate} Hz, {channels} channel, {count} frames; signal nearly silent. "
                        "Check mute and input level.")
            return (f"Microphone test passed: {details['device_name']} (device {details['device_id']}), "
                    f"{sample_rate} Hz, {channels} channel, {count} frames, RMS {rms:.3f}.")
        except VoiceOperationCancelled:
            raise
        except Exception as exc:
            return f"Microphone test failed: {type(exc).__name__}: {exc}"

    def record_and_playback(self, device_name: str | None = None,
                            on_level: Optional[Callable[[float], None]] = None,
                            on_metrics: Optional[Callable[[dict], None]] = None,
                            cancel_event: threading.Event | None = None) -> str:
        """Record a short sample in memory and play it; no recording file is created."""
        try:
            audio, sample_rate, channels, details = self.capture_microphone(
                device_name, duration_seconds=1.5, cancel_event=cancel_event,
                on_level=on_level, on_metrics=on_metrics
            )
            sd = importlib.import_module("sounddevice")
            sd.play(audio, samplerate=sample_rate, blocking=True)
            return (f"Played temporary {audio.shape[0]}-frame sample from {details['device_name']} "
                    f"(device {details['device_id']}, {sample_rate} Hz, {channels} channel).")
        except VoiceOperationCancelled:
            raise
        except Exception as exc:
            return f"Microphone playback test failed: {type(exc).__name__}: {exc}"

    def transcribe_wav_file(self, file_path: str | Path, model_size: str = "tiny",
                            vad_filter: bool = True,
                            on_stage: Optional[Callable[[str], None]] = None,
                            on_metrics: Optional[Callable[[dict], None]] = None,
                            cancel_event: threading.Event | None = None) -> dict:
        audio, sample_rate, channels = self.read_wav_file(file_path)
        result = self.transcribe_audio(audio, sample_rate, channels, model_size, vad_filter,
                                       cancel_event=cancel_event, on_stage=on_stage, on_metrics=on_metrics)
        result["metrics"]["source_file"] = str(Path(file_path).resolve())
        return result

    def verify_tts(self) -> str:
        """Speak a short test sentence and confirm SAPI/pyttsx3 reports success."""
        if platform.system() == "Windows":
            command = (
                "Add-Type -AssemblyName System.Speech; "
                "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                "if ($s.GetInstalledVoices().Count -lt 1) { throw 'No installed SAPI voices' }; "
                "$s.Speak('ASTER AI voice test'); $s.Dispose(); Write-Output 'SAPI test passed'"
            )
            try:
                result = subprocess.run(["powershell", "-NoProfile", "-Command", command],
                                        capture_output=True, text=True, timeout=15,
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                if result.returncode == 0:
                    return result.stdout.strip() or "Windows SAPI test passed."
                return f"Windows SAPI test failed: {result.stderr.strip() or result.stdout.strip()}"
            except Exception as exc:
                return f"Windows SAPI test failed: {exc}"
        if not _module_available("pyttsx3"):
            return "TTS unavailable: install pyttsx3 or use Windows SAPI."
        try:
            engine = importlib.import_module("pyttsx3").init()
            engine.say("ASTER AI voice test")
            engine.runAndWait()
            return "pyttsx3 test passed."
        except Exception as exc:
            return f"pyttsx3 test failed: {exc}"

    def _track_worker(self, worker: threading.Thread) -> None:
        with self._workers_lock:
            self._workers.add(worker)

    def _worker_done(self) -> None:
        current = threading.current_thread()
        with self._workers_lock:
            self._workers.discard(current)

    def stop_speaking(self) -> None:
        with self._tts_lock:
            proc = self._tts_proc
            self._tts_proc = None
        if proc and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                logger.debug("Could not terminate SAPI process", exc_info=True)

    def speak_async(
        self, text: str, rate: int = 1, volume: int = 90,
        on_start: Optional[Callable[[], None]] = None,
        on_done: Optional[Callable[[], None]] = None,
        on_error: Optional[Callable[[str], None]] = None,
    ) -> None:
        clean = " ".join((text or "").strip().split())
        if not clean or not self.capabilities.tts_available:
            if on_error and clean:
                on_error(f"TTS is unavailable: {self.capabilities.tts_backend}")
            if on_done:
                on_done()
            return
        clean = clean.replace("```", " code block ").replace("`", "")[:1400]
        self.stop_speaking()

        def _worker() -> None:
            proc = None
            try:
                if on_start:
                    on_start()
                if platform.system() == "Windows":
                    escaped = clean.replace("'", "''")
                    ps = ("Add-Type -AssemblyName System.Speech; "
                          "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                          f"$s.Rate = {max(-10, min(10, int(rate)))}; "
                          f"$s.Volume = {max(0, min(100, int(volume)))}; $s.Speak('{escaped}')")
                    with self._tts_lock:
                        proc = subprocess.Popen(["powershell", "-NoProfile", "-Command", ps],
                                                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                                text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                        self._tts_proc = proc
                    _, stderr = proc.communicate(timeout=120)
                    if proc.returncode:
                        raise RuntimeError(stderr.strip() or f"PowerShell exited with {proc.returncode}")
                else:
                    engine = importlib.import_module("pyttsx3").init()
                    engine.setProperty("volume", max(0.0, min(1.0, volume / 100.0)))
                    engine.say(clean)
                    engine.runAndWait()
            except Exception as exc:
                if proc and proc.poll() is None:
                    try:
                        proc.terminate()
                    except Exception:
                        logger.debug("Could not terminate timed-out SAPI process", exc_info=True)
                logger.warning("Offline TTS playback error: %s", exc)
                if on_error:
                    try:
                        on_error(f"TTS playback failed: {exc}")
                    except Exception:
                        logger.exception("TTS error callback failed")
            finally:
                with self._tts_lock:
                    if self._tts_proc is proc:
                        self._tts_proc = None
                if on_done:
                    try:
                        on_done()
                    except Exception:
                        logger.exception("TTS completion callback failed")
                self._worker_done()

        worker = threading.Thread(target=_worker, name="AsterTTS", daemon=True)
        self._track_worker(worker)
        worker.start()

    def record_and_transcribe_async(
        self, model_size: str = "tiny", max_seconds: int = 12,
        on_level: Optional[Callable[[float], None]] = None,
        on_result: Optional[Callable[[str], None]] = None,
        on_error: Optional[Callable[[str], None]] = None,
        device_name: str | None = None,
        vad_filter: bool = True,
        on_stage: Optional[Callable[[str], None]] = None,
        on_metrics: Optional[Callable[[dict], None]] = None,
        on_terminal: Optional[Callable[[str, str], None]] = None,
    ) -> bool:
        def reject_start(message: str) -> bool:
            if on_error:
                on_error(message)
            if on_stage:
                on_stage("Voice error")
            if on_terminal:
                on_terminal("error", message)
            return False

        if model_size.lower() not in WHISPER_REPOSITORIES:
            return reject_start("Choose Whisper Tiny or Base in Settings.")
        if not self.capabilities.stt_available:
            return reject_start(self.capabilities.stt_note)
        if self.whisper_cache_path(model_size) is None:
            return reject_start(
                f"Whisper {model_size.title()} is not cached. Select Download Whisper model in "
                "Settings while online, then transcription will work offline."
            )
        with self._workers_lock:
            if self._stt_worker and self._stt_worker.is_alive():
                return reject_start("Speech recognition is still stopping. Wait a moment, then try again.")
        self._stt_stop.clear()
        self._recording_stop.clear()
        self._stt_cancel.clear()

        def _worker() -> None:
            terminal_status = "error"
            terminal_message = "Voice operation ended without a result."
            try:
                if on_stage:
                    on_stage("Recording")
                audio, sample_rate, channels, details = self.capture_microphone(
                    device_name, duration_seconds=max_seconds,
                    stop_event=self._recording_stop, cancel_event=self._stt_cancel,
                    on_level=on_level, on_metrics=on_metrics,
                )
                result = self.transcribe_audio(
                    audio, sample_rate, channels, model_size, vad_filter,
                    cancel_event=self._stt_cancel,
                    on_stage=on_stage, on_metrics=on_metrics,
                )
                terminal_status = "empty" if not result["text"] else "complete"
                terminal_message = (
                    "No speech recognized. Check microphone level, language, or temporarily disable VAD."
                    if not result["text"] else result["text"]
                )
                if on_result:
                    on_result(result["text"])
                if on_stage and terminal_status == "complete":
                    on_stage("Complete")
                if on_metrics:
                    on_metrics({"selected_device": details["device_name"],
                                "device_id": details["device_id"], **result["metrics"]})
            except VoiceOperationCancelled as exc:
                terminal_status = "cancelled"
                terminal_message = str(exc)
                if on_stage:
                    on_stage("Cancelled")
            except Exception as exc:
                terminal_status = "error"
                terminal_message = f"{type(exc).__name__}: {exc}"
                if on_error:
                    on_error(terminal_message)
                if on_stage:
                    on_stage("Voice error")
            finally:
                try:
                    if on_terminal:
                        on_terminal(terminal_status, terminal_message)
                finally:
                    self._worker_done()

        worker = threading.Thread(target=_worker, name="AsterSTT", daemon=True)
        self._stt_worker = worker
        self._track_worker(worker)
        worker.start()
        return True

    def stop_listening(self) -> None:
        """Stop capture and transcribe audio collected so far."""
        self._recording_stop.set()

    def cancel_voice_operation(self) -> None:
        """Cancel capture/transcription, reporting completion after native work returns."""
        self.reset_audio_amplitude()
        self._recording_stop.set()
        self._stt_cancel.set()
        self._stt_stop.set()

    def shutdown(self, timeout: float = 0.2) -> bool:
        """Request cancellation and return whether all voice workers stopped by timeout."""
        self.cancel_voice_operation()
        self.stop_speaking()
        with self._workers_lock:
            workers = list(self._workers)
        for worker in workers:
            worker.join(timeout=max(0.0, timeout))
        return all(not worker.is_alive() for worker in workers)
