"""How hard the computer works while a model trains: memory of this process, the GPU's memory and use, and the
CPU time this process takes. Read from the operating system without extra packages; what a system does not
report is None.

A ``Sampler`` reads these in a thread of its own, so the training loop never waits for them.
"""

from __future__ import annotations

import os
import re
import resource
import subprocess
import sys
import threading
import time
from typing import Any

import torch

SAMPLE_SECONDS = 2.0


def _rss() -> int | None:
    """The memory this process holds now (resident set), in bytes."""
    try:
        if sys.platform.startswith("linux"):
            with open("/proc/self/statm") as f:
                return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        out = subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())], capture_output=True, text=True, timeout=2)
        return int(out.stdout.strip()) * 1024
    except (OSError, ValueError, subprocess.SubprocessError):
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # the peak: better than nothing
        return peak if sys.platform == "darwin" else peak * 1024


def _apple_gpu() -> tuple[float | None, int | None]:
    """Use of the Apple GPU (percent) and the memory it has in use (bytes), as macOS reports them."""
    try:
        out = subprocess.run(["ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"], capture_output=True,
                             text=True, timeout=2).stdout
    except (OSError, subprocess.SubprocessError):
        return None, None
    use = re.search(r'"Device Utilization %"=(\d+)', out)
    mem = re.search(r'"In use system memory"=(\d+)', out)
    return (float(use.group(1)) if use else None), (int(mem.group(1)) if mem else None)


def device_memory(device: str) -> int | None:
    """The memory PyTorch has taken on the training device (bytes); None on the CPU."""
    try:
        if device == "cuda":
            return int(torch.cuda.memory_reserved()) if torch.cuda.is_available() else None
        if device == "mps":
            return int(torch.mps.driver_allocated_memory())
    except (RuntimeError, AttributeError):
        return None
    return None


def gpu_use(device: str) -> tuple[float | None, int | None]:
    """GPU use in percent and the memory in use on it, where the system tells."""
    if device == "cuda" and torch.cuda.is_available():
        try:
            free, total = torch.cuda.mem_get_info()
            used = int(total - free)
        except RuntimeError:
            used = None
        try:
            return float(torch.cuda.utilization()), used  # needs pynvml
        except Exception:  # noqa: BLE001  (any failure means: not reported)
            return None, used
    if sys.platform == "darwin":
        return _apple_gpu()
    return None, None


class Sampler:
    """Reads the system every few seconds in the background; ``latest()`` gives the last reading."""

    def __init__(self, device: str, every: float = SAMPLE_SECONDS) -> None:
        self.device, self.every = device, every
        self._latest: dict[str, Any] = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._cpu = (time.monotonic(), time.process_time())

    def _read(self) -> None:
        now, cpu = time.monotonic(), time.process_time()
        wall = now - self._cpu[0]
        cpu_share = 100 * (cpu - self._cpu[1]) / wall if wall > 0.2 else None
        self._cpu = (now, cpu)
        use, gpu_mem = gpu_use(self.device)
        self._latest = {"rss": _rss(), "device_mem": device_memory(self.device), "gpu": use, "gpu_mem": gpu_mem,
                        "cpu": round(cpu_share, 1) if cpu_share is not None else None}

    def _run(self) -> None:
        while not self._stop.wait(self.every):
            self._read()

    def __enter__(self) -> Sampler:
        self._read()
        self._thread = threading.Thread(target=self._run, name="heimgeist-telemetry", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()

    def latest(self) -> dict[str, Any]:
        return dict(self._latest)


def snapshot(device: str = "cpu") -> dict[str, Any]:
    """One reading now (for the monitor while nothing trains)."""
    use, gpu_mem = gpu_use(device)
    return {"rss": _rss(), "gpu": use, "gpu_mem": gpu_mem}
