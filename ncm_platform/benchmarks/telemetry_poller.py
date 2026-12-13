"""Background 250ms in-flight GPU VRAM and Host RAM telemetry poller.

Pure Python (stdlib only: ctypes + subprocess + threading). Substantiates in-flight
peak accelerator memory and host RAM / CPU offload footprint during live inference,
rather than relying only on post-request snapshots.
"""

from __future__ import annotations

import ctypes
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import os
import subprocess
import threading
import time
from typing import Any, Callable, Dict, List, Optional


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


@dataclass(frozen=True)
class HostRamSample:
    timestamp_utc: str
    used_gib: float
    total_gib: float
    used_pct: float
    source: str


def sample_host_ram() -> Optional[HostRamSample]:
    """Read host physical RAM usage (Windows GlobalMemoryStatusEx, POSIX /proc/meminfo fallback)."""
    try:
        if os.name == "nt":
            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
                total_gib = stat.ullTotalPhys / float(1024 ** 3)
                avail_gib = stat.ullAvailPhys / float(1024 ** 3)
                used_gib = max(0.0, total_gib - avail_gib)
                pct = (used_gib / total_gib * 100.0) if total_gib > 0 else 0.0
                return HostRamSample(
                    timestamp_utc=_utc_now(),
                    used_gib=round(used_gib, 4),
                    total_gib=round(total_gib, 4),
                    used_pct=round(pct, 2),
                    source="windows_GlobalMemoryStatusEx",
                )
        elif os.path.exists("/proc/meminfo"):
            info: Dict[str, int] = {}
            with open("/proc/meminfo", "r", encoding="utf-8") as fh:
                for line in fh:
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        info[parts[0].rstrip(":")] = int(parts[1])
            total_kib = info.get("MemTotal", 0)
            avail_kib = info.get("MemAvailable", info.get("MemFree", 0))
            if total_kib > 0:
                total_gib = total_kib / float(1024 ** 2)
                used_gib = max(0.0, (total_kib - avail_kib) / float(1024 ** 2))
                return HostRamSample(
                    timestamp_utc=_utc_now(),
                    used_gib=round(used_gib, 4),
                    total_gib=round(total_gib, 4),
                    used_pct=round((used_gib / total_gib) * 100.0, 2),
                    source="linux_proc_meminfo",
                )
    except Exception:
        return None
    return None


@dataclass(frozen=True)
class GpuVramSnapshot:
    timestamp_utc: str
    used_gib: float
    total_gib: float
    source: str


def sample_gpu_vram() -> Optional[GpuVramSnapshot]:
    """Read live GPU memory usage via nvidia-smi."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            encoding="utf-8",
            timeout=5,
        ).strip()
        first = out.splitlines()[0]
        used_mib, total_mib = [float(x.strip()) for x in first.split(",")[:2]]
        return GpuVramSnapshot(
            timestamp_utc=_utc_now(),
            used_gib=round(used_mib / 1024.0, 4),
            total_gib=round(total_mib / 1024.0, 4),
            source="nvidia-smi",
        )
    except Exception:
        return None


class InFlightTelemetryPoller:
    """Context manager polling GPU VRAM and Host RAM on a background thread during live execution."""

    def __init__(
        self,
        *,
        interval_s: float = 0.25,
        gpu_sampler: Callable[[], Optional[GpuVramSnapshot]] = sample_gpu_vram,
        host_sampler: Callable[[], Optional[HostRamSample]] = sample_host_ram,
    ) -> None:
        self.interval_s = max(0.05, float(interval_s))
        self._gpu_sampler = gpu_sampler
        self._host_sampler = host_sampler
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.gpu_samples: List[GpuVramSnapshot] = []
        self.host_samples: List[HostRamSample] = []

    def _poll_once(self) -> None:
        g = self._gpu_sampler()
        if g is not None:
            self.gpu_samples.append(g)
        h = self._host_sampler()
        if h is not None:
            self.host_samples.append(h)

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._poll_once()
            self._stop.wait(self.interval_s)

    def __enter__(self) -> "InFlightTelemetryPoller":
        self._stop.clear()
        self._poll_once()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="ncm-inflight-telemetry")
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        self._poll_once()

    def summary(self) -> Dict[str, Any]:
        peak_gpu = max((s.used_gib for s in self.gpu_samples), default=None)
        total_gpu = max((s.total_gib for s in self.gpu_samples), default=None)
        peak_gpu_pct = round((peak_gpu / total_gpu) * 100.0, 2) if (peak_gpu is not None and total_gpu) else None

        peak_host = max((s.used_gib for s in self.host_samples), default=None)
        min_host = min((s.used_gib for s in self.host_samples), default=None)
        total_host = max((s.total_gib for s in self.host_samples), default=None)
        delta_host = round(peak_host - min_host, 4) if (peak_host is not None and min_host is not None) else None

        return {
            "gpu_sample_count": len(self.gpu_samples),
            "in_flight_peak_vram_gib": round(peak_gpu, 4) if peak_gpu is not None else None,
            "gpu_total_gib": round(total_gpu, 4) if total_gpu is not None else None,
            "in_flight_peak_vram_pct": peak_gpu_pct,
            "host_sample_count": len(self.host_samples),
            "in_flight_peak_host_ram_gib": round(peak_host, 4) if peak_host is not None else None,
            "in_flight_delta_host_ram_gib": delta_host,
            "host_total_gib": round(total_host, 4) if total_host is not None else None,
            "gpu_source": self.gpu_samples[0].source if self.gpu_samples else None,
            "host_source": self.host_samples[0].source if self.host_samples else None,
        }
