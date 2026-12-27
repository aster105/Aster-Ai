"""Small in-process performance and thermal diagnostics; never invents unavailable values."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, asdict
from typing import Optional

import psutil


@dataclass
class PerformanceSnapshot:
    profile: str = "balanced"
    model_load_ms: Optional[float] = None
    first_token_ms: Optional[float] = None
    generation_tps: Optional[float] = None
    total_ms: Optional[float] = None
    memory_retrieval_ms: Optional[float] = None
    whisper_ms: Optional[float] = None
    whisper_load_ms: Optional[float] = None
    prompt_tps: Optional[float] = None
    events: str = "No model load/unload events recorded."
    ram_peak_gb: Optional[float] = None
    vram_mb: Optional[float] = None
    app_cpu_percent: Optional[float] = None
    app_ram_mb: Optional[float] = None


class PerformanceDiagnostics:
    def __init__(self):
        self._lock = threading.Lock()
        self.snapshot = PerformanceSnapshot()

    def update(self, **values):
        with self._lock:
            for key, value in values.items():
                setattr(self.snapshot, key, value)

    def render(self) -> str:
        with self._lock:
            s = asdict(self.snapshot)
        def fmt(key, unit):
            return "Unavailable" if s[key] is None else f"{s[key]:.2f} {unit} (measured)"
        return (f"Profile: {s['profile']}\nModel loading: {fmt('model_load_ms', 'ms')}\n"
                f"Time to first token: {fmt('first_token_ms', 'ms')}\n"
                f"Generation: {fmt('generation_tps', 'tokens/sec')}\nTotal response: {fmt('total_ms', 'ms')}\n"
                f"Memory retrieval: {fmt('memory_retrieval_ms', 'ms')}\nWhisper initialization: {fmt('whisper_load_ms', 'ms')}\n"
                f"Whisper transcription: {fmt('whisper_ms', 'ms')}\n"
                f"Prompt processing speed: {fmt('prompt_tps', 'tokens/sec')}\n"
                f"Peak RAM: {fmt('ram_peak_gb', 'GB')}\nVRAM: {fmt('vram_mb', 'MB')}\n"
                f"Application CPU: {fmt('app_cpu_percent', '%')}\n"
                f"Application RAM: {fmt('app_ram_mb', 'MB')}\n"
                f"Model events: {s['events']}\nModel requirement: estimated from model file size.")


DIAGNOSTICS = PerformanceDiagnostics()


def temperature_readings() -> dict[str, Optional[float]]:
    """Read sensors exposed by psutil; missing/unsupported sensors stay None."""
    result = {"CPU": None, "GPU": None}
    try:
        for group, entries in (psutil.sensors_temperatures(fahrenheit=False) or {}).items():
            for entry in entries:
                label = (entry.label or group).lower()
                key = "GPU" if any(x in label for x in ("gpu", "radeon", "amdgpu")) else "CPU"
                if entry.current is not None and result[key] is None:
                    result[key] = float(entry.current)
    except (AttributeError, OSError):
        pass
    return result


def thermal_pressure(readings: dict, warning_c: float) -> bool:
    vals = [v for v in readings.values() if v is not None]
    return bool(vals and max(vals) >= warning_c)


class PressureHysteresis:
    """Engage on pressure; recover only after multiple clear samples."""
    def __init__(self, clear_samples: int = 5):
        self.active = False
        self._clear = 0
        self.clear_samples = clear_samples

    def update(self, pressure: bool) -> bool:
        if pressure:
            self.active = True
            self._clear = 0
        elif self.active:
            self._clear += 1
            if self._clear >= self.clear_samples:
                self.active = False
                self._clear = 0
        return self.active


def benchmark_prompt(client, model_id: str, prompt: str, stop_event: threading.Event, ensure_loaded=None) -> dict:
    """One explicitly requested sample; caller controls cold/warm setup and cancellation."""
    if stop_event.is_set():
        raise RuntimeError("Benchmark cancelled before start.")
    before = psutil.virtual_memory().used / 1024**3
    started = time.perf_counter(); first = None; chunks = []
    for chunk in client.stream_chat(model_id, [{"role": "user", "content": prompt}], max_tokens=256, stop_event=stop_event):
        if first is None: first = time.perf_counter()
        chunks.append(chunk)
    total = time.perf_counter() - started
    after = psutil.virtual_memory().used / 1024**3
    chars = sum(len(c) for c in chunks)
    estimated_tokens = max(1, chars // 4)
    return {"first_token_ms": None if first is None else (first-started)*1000,
            "total_ms": total*1000, "generation_tps_estimate": estimated_tokens/max(total, .001),
            "ram_delta_gb": after-before, "ram_peak_gb": after, "response": "".join(chunks)}
