"""Offline Voice I/O: Windows SAPI TTS + optional local STT (sounddevice + faster-whisper)."""

from __future__ import annotations

import logging
import platform
import subprocess
import threading
from dataclasses import dataclass
from typing import Callable, Optional

logger = logging.getLogger(__name__)


@dataclass
class VoiceCapabilities:
    """Honest runtime detection of offline speech backends."""

    tts_available: bool
    tts_backend: str
    stt_available: bool
    stt_backend: str
    stt_note: str


def detect_voice_capabilities() -> VoiceCapabilities:
    tts_ok = False
    tts_backend = "Unavailable"
    if platform.system() == "Windows":
        tts_ok = True
        tts_backend = "Windows SAPI (Offline)"
    else:
        try:
            import pyttsx3  # noqa: F401
            tts_ok = True
            tts_backend = "pyttsx3 (Offline)"
        except ImportError:
            pass

    has_sd = False
    has_whisper = False
    try:
        import sounddevice  # noqa: F401
        has_sd = True
    except ImportError:
        pass
    try:
        import faster_whisper  # noqa: F401
        has_whisper = True
    except ImportError:
        pass

    if has_sd and has_whisper:
        return VoiceCapabilities(
            tts_available=tts_ok,
            tts_backend=tts_backend,
            stt_available=True,
            stt_backend="sounddevice + faster-whisper (Offline)",
            stt_note="Ready for offline microphone transcription.",
        )

    missing = []
    if not has_sd:
        missing.append("sounddevice")
    if not has_whisper:
        missing.append("faster-whisper")
    return VoiceCapabilities(
        tts_available=tts_ok,
        tts_backend=tts_backend,
        stt_available=False,
        stt_backend="Not Installed",
        stt_note=(
            f"Optional offline STT packages missing: {', '.join(missing)}. "
            "Install them to enable live microphone transcription."
        ),
    )


class VoiceEngine:
    """Thread-safe offline Text-to-Speech and optional Speech-to-Text controller."""

    def __init__(self) -> None:
        self.capabilities = detect_voice_capabilities()
        self._tts_proc: Optional[subprocess.Popen] = None
        self._tts_lock = threading.Lock()
        self._stt_stop = threading.Event()
        self._whisper_model = None

    def stop_speaking(self) -> None:
        with self._tts_lock:
            if self._tts_proc and self._tts_proc.poll() is None:
                try:
                    self._tts_proc.terminate()
                except Exception:
                    pass
                self._tts_proc = None

    def speak_async(
        self,
        text: str,
        rate: int = 1,
        volume: int = 90,
        on_start: Optional[Callable[[], None]] = None,
        on_done: Optional[Callable[[], None]] = None,
    ) -> None:
        clean = " ".join((text or "").strip().split())
        if not clean or not self.capabilities.tts_available:
            if on_done:
                on_done()
            return

        # Keep speech concise & avoid reading raw markdown fences aloud
        clean = clean.replace("```", " code block ").replace("`", "")[:1400]
        self.stop_speaking()

        def _worker() -> None:
            if on_start:
                on_start()
            try:
                if platform.system() == "Windows":
                    # Escape single quotes for safe PowerShell literal string (no command injection!)
                    escaped = clean.replace("'", "''")
                    safe_rate = max(-10, min(10, int(rate)))
                    safe_vol = max(0, min(100, int(volume)))
                    ps = (
                        "Add-Type -AssemblyName System.Speech; "
                        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                        f"$s.Rate = {safe_rate}; $s.Volume = {safe_vol}; "
                        f"$s.Speak('{escaped}')"
                    )
                    with self._tts_lock:
                        self._tts_proc = subprocess.Popen(
                            ["powershell", "-NoProfile", "-Command", ps],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                        )
                        proc = self._tts_proc
                    proc.wait(timeout=120)
                else:
                    import pyttsx3

                    engine = pyttsx3.init()
                    engine.setProperty("volume", max(0.0, min(1.0, volume / 100.0)))
                    engine.say(clean)
                    engine.runAndWait()
            except Exception as exc:
                logger.warning("Offline TTS playback error: %s", exc)
            finally:
                with self._tts_lock:
                    self._tts_proc = None
                if on_done:
                    on_done()

        threading.Thread(target=_worker, name="AsterTTS", daemon=True).start()

    def record_and_transcribe_async(
        self,
        model_size: str = "base",
        max_seconds: int = 12,
        on_level: Optional[Callable[[float], None]] = None,
        on_result: Optional[Callable[[str], None]] = None,
        on_error: Optional[Callable[[str], None]] = None,
    ) -> bool:
        """Record microphone audio and transcribe offline with faster-whisper if installed."""
        if not self.capabilities.stt_available:
            if on_error:
                on_error(self.capabilities.stt_note)
            return False

        self._stt_stop.clear()

        def _worker() -> None:
            try:
                import numpy as np
                import sounddevice as sd
                from faster_whisper import WhisperModel

                sample_rate = 16000
                chunks = []

                def _cb(indata, frames, time_info, status):
                    chunks.append(indata.copy())
                    if on_level:
                        rms = float(np.sqrt(np.mean(np.square(indata))))
                        on_level(min(1.0, rms * 10.0))

                with sd.InputStream(
                    samplerate=sample_rate,
                    channels=1,
                    dtype="float32",
                    callback=_cb,
                ):
                    elapsed = 0.0
                    while elapsed < max_seconds and not self._stt_stop.is_set():
                        self._stt_stop.wait(0.1)
                        elapsed += 0.1

                if not chunks:
                    if on_error:
                        on_error("No audio captured from microphone.")
                    return

                audio = np.concatenate(chunks, axis=0).flatten()
                if self._whisper_model is None:
                    # CPU int8 keeps 4GB RX 6500M VRAM completely free for LLMs!
                    self._whisper_model = WhisperModel(
                        model_size, device="cpu", compute_type="int8"
                    )
                segments, _ = self._whisper_model.transcribe(audio, vad_filter=True)
                transcript = " ".join(seg.text.strip() for seg in segments).strip()
                if on_result:
                    on_result(transcript)
            except Exception as exc:
                if on_error:
                    on_error(f"Voice transcription error: {exc}")

        threading.Thread(target=_worker, name="AsterSTT", daemon=True).start()
        return True

    def stop_listening(self) -> None:
        self._stt_stop.set()
