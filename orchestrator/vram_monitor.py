"""Live GPU free-VRAM monitor using pynvml (primary) with stdlib nvidia-smi fallback."""

from __future__ import annotations

import subprocess
import time
from typing import Callable, Literal

from pydantic import BaseModel


class VRAMSnapshot(BaseModel):
    """Point-in-time GPU memory telemetry snapshot."""

    available: bool = False
    gpu_name: str = "CPU / No NVIDIA GPU"
    total_gb: float = 0.0
    free_gb: float = 0.0
    used_gb: float = 0.0
    source: Literal["pynvml", "nvidia-smi", "unavailable"] = "unavailable"

    @property
    def badge_text(self) -> str:
        """Compact UI badge text for the drawer status bar."""
        if not self.available or self.total_gb <= 0.0:
            return "VRAM: N/A"
        return f"VRAM: {self.free_gb:.1f}/{self.total_gb:.1f} GB"


def _probe_pynvml() -> VRAMSnapshot | None:
    try:
        import pynvml  # type: ignore[import-not-found]
    except ImportError:
        return None

    initialized = False
    try:
        pynvml.nvmlInit()
        initialized = True
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        raw_name = pynvml.nvmlDeviceGetName(handle)
        gpu_name = raw_name.decode("utf-8", errors="ignore") if isinstance(raw_name, bytes) else str(raw_name)
        gib = float(1024 ** 3)
        return VRAMSnapshot(
            available=True,
            gpu_name=gpu_name.strip(),
            total_gb=round(info.total / gib, 2),
            free_gb=round(info.free / gib, 2),
            used_gb=round(info.used / gib, 2),
            source="pynvml",
        )
    except Exception:
        return None
    finally:
        if initialized:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass


def _parse_nvidia_smi_csv(stdout: str) -> VRAMSnapshot | None:
    for line in stdout.splitlines():
        cleaned = line.strip()
        if not cleaned:
            continue
        parts = [p.strip() for p in cleaned.split(",")]
        if len(parts) < 4:
            continue
        try:
            name = parts[0]
            total_mib = float(parts[1])
            free_mib = float(parts[2])
            used_mib = float(parts[3])
        except ValueError:
            continue
        return VRAMSnapshot(
            available=True,
            gpu_name=name,
            total_gb=round(total_mib / 1024.0, 2),
            free_gb=round(free_mib / 1024.0, 2),
            used_gb=round(used_mib / 1024.0, 2),
            source="nvidia-smi",
        )
    return None


def _probe_nvidia_smi() -> VRAMSnapshot | None:
    from core.subprocess_utils import hidden_subprocess_kwargs

    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free,memory.used",
                "--format=csv,noheader,nounits",
            ],
            shell=False,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
            **hidden_subprocess_kwargs(),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0 or not proc.stdout:
        return None
    return _parse_nvidia_smi_csv(proc.stdout)


def default_vram_probe() -> VRAMSnapshot:
    """Probe GPU VRAM via pynvml first, then nvidia-smi, degrading cleanly to unavailable."""
    snap = _probe_pynvml()
    if snap is not None:
        return snap
    snap = _probe_nvidia_smi()
    if snap is not None:
        return snap
    return VRAMSnapshot()


class VRAMMonitor:
    """Cached live VRAM headroom monitor guarding Sidekick's single-slot 6 GB GPU policy."""

    def __init__(
        self,
        *,
        cache_ttl_sec: float = 3.0,
        probe_fn: Callable[[], VRAMSnapshot] | None = None,
    ) -> None:
        self._cache_ttl_sec = max(0.0, cache_ttl_sec)
        self._probe_fn = probe_fn or default_vram_probe
        self._cached: VRAMSnapshot | None = None
        self._cached_at: float = 0.0

    def snapshot(self, *, force: bool = False) -> VRAMSnapshot:
        """Return the latest VRAMSnapshot, refreshing when cache TTL expires or forced."""
        now = time.monotonic()
        if (
            not force
            and self._cached is not None
            and (now - self._cached_at) < self._cache_ttl_sec
        ):
            return self._cached
        try:
            snap = self._probe_fn()
        except Exception:
            snap = VRAMSnapshot()
        self._cached = snap
        self._cached_at = now
        return snap

    def has_headroom(self, min_free_gb: float, *, force: bool = False) -> tuple[bool, VRAMSnapshot]:
        """Return (has_headroom, snapshot). Returns True when no NVIDIA GPU is detected."""
        snap = self.snapshot(force=force)
        if not snap.available:
            return True, snap
        return (snap.free_gb >= min_free_gb), snap
