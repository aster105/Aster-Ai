"""Real-time CPU, RAM, and AMD GPU/VRAM monitoring without fabricated metrics."""

from __future__ import annotations

import logging
import platform
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Optional

import psutil

logger = logging.getLogger(__name__)


@dataclass
class HardwareStats:
    """Live system snapshot; None indicates a metric could not be read reliably."""

    cpu_percent: float = 0.0
    cpu_name: str = ""
    ram_used_gb: float = 0.0
    ram_total_gb: float = 0.0
    ram_percent: float = 0.0
    gpu_name: str = "AMD Radeon RX 6500M"
    gpu_percent: Optional[float] = None
    vram_used_mb: Optional[float] = None
    vram_total_mb: Optional[float] = None
    gpu_status: str = "probing"
    timestamp: float = 0.0
    app_cpu_percent: Optional[float] = None
    app_ram_mb: Optional[float] = None


class HardwareMonitor:
    """Lightweight background monitor tuned for Windows + AMD Ryzen/Radeon laptops."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._cpu_name = self._detect_cpu_name()
        self._gpu_name, self._vram_total_mb = self._detect_primary_gpu()
        # Prime psutil cpu_percent so first sample is meaningful.
        psutil.cpu_percent(interval=None)
        self._process = None
        app_ram_mb: Optional[float] = None
        try:
            self._process = psutil.Process()
            self._process.cpu_percent(interval=None)
            app_ram_mb = float(self._process.memory_info().rss) / (1024 ** 2)
        except (psutil.Error, OSError):
            self._process = None
        vm = psutil.virtual_memory()
        self._latest = HardwareStats(
            cpu_percent=0.0,
            cpu_name=self._cpu_name,
            ram_used_gb=vm.used / (1024 ** 3),
            ram_total_gb=vm.total / (1024 ** 3),
            ram_percent=vm.percent,
            gpu_name=self._gpu_name,
            gpu_percent=None,
            vram_used_mb=None,
            vram_total_mb=self._vram_total_mb,
            gpu_status="initializing",
            timestamp=time.time(),
            app_cpu_percent=0.0 if self._process is not None else None,
            app_ram_mb=app_ram_mb,
        )
        self._last_gpu_poll = 0.0

    def _sample_process(self) -> tuple[Optional[float], Optional[float]]:
        """Read this application's CPU % and resident RAM MB from the existing 1 Hz poll."""
        if self._process is None:
            return None, None
        try:
            cpu = float(self._process.cpu_percent(interval=None))
            ram_mb = float(self._process.memory_info().rss) / (1024 ** 2)
            return cpu, ram_mb
        except (psutil.Error, OSError):
            return None, None

    @staticmethod
    def _detect_cpu_name() -> str:
        if platform.system() == "Windows":
            try:
                res = subprocess.run(
                    [
                        "powershell",
                        "-NoProfile",
                        "-Command",
                        "(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name)",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=5,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                name = res.stdout.strip()
                if name:
                    return name
            except Exception:
                pass
        return platform.processor() or "CPU"

    @staticmethod
    def _detect_primary_gpu() -> tuple[str, Optional[float]]:
        """Detect discrete GPU (preferring RX 6500M / highest AdapterRAM)."""
        if platform.system() != "Windows":
            return "GPU", None
        try:
            script = (
                "Get-CimInstance Win32_VideoController | "
                "Sort-Object AdapterRAM -Descending | "
                "Select-Object -First 1 | "
                "ForEach-Object { \"$($_.Name)|$($_.AdapterRAM)\" }"
            )
            res = subprocess.run(
                ["powershell", "-NoProfile", "-Command", script],
                capture_output=True,
                text=True,
                timeout=6,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            line = res.stdout.strip()
            if "|" in line:
                name, raw_ram = line.split("|", 1)
                ram_mb = float(raw_ram.strip()) / (1024 ** 2) if raw_ram.strip().isdigit() else None
                return name.strip(), ram_mb
        except Exception as exc:
            logger.debug("GPU detection failed: %s", exc)
        return "GPU", None

    @staticmethod
    def _poll_windows_gpu_counters() -> tuple[Optional[float], Optional[float], str]:
        """Read real Windows GPU Engine % and Dedicated VRAM MB via performance counters."""
        script = (
            "$eng = Get-Counter '\\GPU Engine(*engtype_3D)\\Utilization Percentage' -ErrorAction SilentlyContinue; "
            "$gpuPct = if ($eng) { ($eng.CounterSamples | Measure-Object -Property CookedValue -Sum).Sum } else { -1 }; "
            "$mem = Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage' -ErrorAction SilentlyContinue; "
            "$vramB = if ($mem) { ($mem.CounterSamples | Measure-Object -Property CookedValue -Maximum).Maximum } else { -1 }; "
            "Write-Output (\"{0:F2}|{1:F0}\" -f $gpuPct, $vramB)"
        )
        try:
            res = subprocess.run(
                ["powershell", "-NoProfile", "-Command", script],
                capture_output=True,
                text=True,
                timeout=5,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            line = res.stdout.strip().splitlines()[-1] if res.stdout.strip() else ""
            if "|" in line:
                p_str, m_str = line.split("|", 1)
                gpu_pct = float(p_str)
                vram_b = float(m_str)
                pct_val = max(0.0, min(100.0, gpu_pct)) if gpu_pct >= 0 else None
                vram_mb = max(0.0, vram_b / (1024 ** 2)) if vram_b >= 0 else None
                if pct_val is not None or vram_mb is not None:
                    return pct_val, vram_mb, "live"
        except Exception as exc:
            logger.debug("GPU counter poll failed: %s", exc)
        return None, None, "unavailable"

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run_loop, name="AsterHardwareMonitor", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _run_loop(self) -> None:
        # Keep essential CPU/RAM/GPU polling active for the entire app lifetime, even
        # while the main window is hidden/minimized. Only visual telemetry UI updates
        # are suspended by the main window; safety/status checks rely on fresh samples.
        while not self._stop.is_set():
            cpu_pct = psutil.cpu_percent(interval=None)
            vm = psutil.virtual_memory()
            app_cpu, app_ram_mb = self._sample_process()
            now = time.time()

            with self._lock:
                gpu_pct = self._latest.gpu_percent
                vram_mb = self._latest.vram_used_mb
                gpu_status = self._latest.gpu_status

            # Poll GPU Windows counters every 3s so PowerShell overhead stays tiny on 8GB RAM.
            if platform.system() == "Windows" and (now - self._last_gpu_poll >= 3.0):
                self._last_gpu_poll = now
                gpu_pct, vram_mb, gpu_status = self._poll_windows_gpu_counters()
            elif platform.system() != "Windows":
                gpu_status = "unavailable"

            with self._lock:
                self._latest = HardwareStats(
                    cpu_percent=float(cpu_pct),
                    cpu_name=self._cpu_name,
                    ram_used_gb=vm.used / (1024 ** 3),
                    ram_total_gb=vm.total / (1024 ** 3),
                    ram_percent=float(vm.percent),
                    gpu_name=self._gpu_name,
                    gpu_percent=gpu_pct,
                    vram_used_mb=vram_mb,
                    vram_total_mb=self._vram_total_mb,
                    gpu_status=gpu_status,
                    timestamp=now,
                    app_cpu_percent=app_cpu,
                    app_ram_mb=app_ram_mb,
                )

            self._stop.wait(1.0)

    def snapshot(self) -> HardwareStats:
        with self._lock:
            return self._latest
