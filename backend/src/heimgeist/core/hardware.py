"""The computer Heimgeist runs on: what it has, how fast it trains a given model, and keeping it awake.

The speed is measured, not guessed: a few training steps of the real model on the real hardware. Results
are cached per model and batch shape, and no measurement runs while a training job uses the hardware.
"""

from __future__ import annotations

import contextlib
import ctypes
import gc
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import torch

from heimgeist.core.model.transformer import ModelConfig, Transformer, build_on_meta

# Training jobs that are running right now; measurements wait for them to finish.
_training = 0
_training_lock = threading.Lock()
_bench_lock = threading.Lock()


@contextlib.contextmanager
def training_running() -> Iterator[None]:
    global _training
    with _training_lock:
        _training += 1
    try:
        yield
    finally:
        with _training_lock:
            _training -= 1


def training_active() -> bool:
    with _training_lock:
        return _training > 0


# ==== what the computer has ===========================================================================


def _run(*cmd: str) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=3).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _ram_bytes() -> int | None:
    if sys.platform == "darwin":
        out = _run("sysctl", "-n", "hw.memsize")
        return int(out) if out.isdigit() else None
    if sys.platform == "win32":
        class Status(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        s = Status()
        s.dwLength = ctypes.sizeof(Status)
        return int(s.ullTotalPhys) if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)) else None  # type: ignore[attr-defined]
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return None


def _cpu_name() -> str:
    if sys.platform == "darwin":
        name = _run("sysctl", "-n", "machdep.cpu.brand_string")
        if name:
            return name
    if sys.platform.startswith("linux"):
        with contextlib.suppress(OSError), open("/proc/cpuinfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine() or "Unknown processor"


@dataclass(frozen=True)
class Machine:
    cpu: str
    cores: int
    ram: int | None  # bytes
    gpus: tuple[str, ...]

    def summary(self) -> str:
        parts = [self.cpu, f"{self.cores} cores"]
        if self.ram:
            parts.append(f"{self.ram / 2**30:.0f} GB memory")
        return " · ".join(parts + list(self.gpus))


@lru_cache(maxsize=1)
def machine() -> Machine:
    gpus: list[str] = []
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            gpus.append(f"{p.name} ({p.total_memory / 2**30:.0f} GB)")
    return Machine(_cpu_name(), os.cpu_count() or 1, _ram_bytes(), tuple(gpus))


def device_memory(device: str) -> int | None:
    """Bytes a training run on this device may use."""
    if device == "cuda" and torch.cuda.is_available():
        return int(torch.cuda.get_device_properties(0).total_memory)
    if device == "mps" and hasattr(torch.mps, "recommended_max_memory"):
        with contextlib.suppress(RuntimeError):
            return int(torch.mps.recommended_max_memory())  # the GPU shares the computer's memory
    return machine().ram


# ==== number formats ===================================================================================

DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16}


def autocast(device: str, precision: str) -> contextlib.AbstractContextManager[Any]:
    """Compute in a 16-bit format where that is safe (mixed precision); 32-bit leaves everything as it is."""
    if precision not in DTYPES:
        return contextlib.nullcontext()
    return torch.autocast(device, dtype=DTYPES[precision])


@lru_cache(maxsize=8)
def supports(device: str, precision: str) -> bool:
    """Whether a 16-bit format trains on this device (tried once on a tiny layer)."""
    if precision == "fp32":
        return True
    try:
        layer = torch.nn.Linear(8, 8).to(device)
        with autocast(device, precision):
            layer(torch.ones(2, 8, device=device)).sum().backward()
        return True
    except (RuntimeError, TypeError, ValueError):
        return False


def auto_precision(device: str) -> tuple[str, str]:
    """The number format to train in, and why."""
    if device == "cpu":
        return "fp32", "Processors without a graphics chip compute 16-bit numbers slowly, often many times slower."
    if supports(device, "bf16"):
        return "bf16", ("The graphics processor computes 16-bit numbers faster. bfloat16 keeps the range of 32-bit "
                        "numbers, so training stays stable without extra measures.")
    if supports(device, "fp16"):
        return "fp16", "The graphics processor computes 16-bit numbers faster; the loss is scaled to avoid underflow."
    return "fp32", "This hardware does not train in a 16-bit format."


# ==== memory ===========================================================================================


def training_memory(cfg: ModelConfig, n_params: int, batch: int, seq_len: int, precision: str) -> dict[str, int]:
    """Bytes for weights and optimiser, and for the activations kept for the backward pass.

    Weights, gradients and Adam's two averages are 32-bit in every format: 16 bytes per parameter. Activations
    per block follow Korthikanti et al. (2022): s·b·h·(34 + 5·a·s/h) bytes in 16-bit, twice that in 32-bit.
    """
    s, b, h, a = seq_len, batch, cfg.d_model, cfg.n_heads
    scale = 1 if precision != "fp32" else 2
    blocks = cfg.n_layers * s * b * h * (34 + 5 * a * s / h) * scale
    logits = 3 * b * s * cfg.vocab_size * 4  # scores, their softmax and its gradient, kept 32-bit
    return {"states": 16 * n_params, "activations": int(blocks + logits)}


# ==== speed ============================================================================================


def _sync(device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def _free(device: str) -> None:
    if device == "mps":
        torch.mps.empty_cache()
    elif device == "cuda":
        torch.cuda.empty_cache()


@dataclass(frozen=True)
class Speed:
    step: float  # seconds per training step
    forward: float  # seconds to compute the loss of one batch without learning
    token: float  # seconds to write one token (batch 1)
    startup: float  # seconds the first steps take longer (preparing the hardware)


BENCH_MEMORY_SHARE = 0.25  # the speed test may use this share of the memory training could use


def measure_speed(cfg: ModelConfig, batch: int, seq_len: int, device: str, precision: str) -> Speed | None:
    """Time a few training steps of this model. None while a training job runs, or if it does not fit.

    A batch that would take more than a quarter of the memory is timed at half the size (repeatedly) and the
    times are scaled up: a test that fills the memory would push the computer into swapping, and the page waits
    for it."""
    if training_active():
        return None
    key = (tuple(sorted(cfg.to_json().items())), batch, seq_len, device, precision)
    if key not in _speeds:
        if len(_speeds) > 32:
            _speeds.clear()
        bench = bench_batch(cfg, batch, seq_len, device, precision)
        speed = _measure(cfg, bench, seq_len, device, precision)
        if speed is not None and bench < batch:
            f = batch / bench
            speed = Speed(speed.step * f, speed.forward * f, speed.token, speed.startup)
        _speeds[key] = speed
    return _speeds[key]


def bench_batch(cfg: ModelConfig, batch: int, seq_len: int, device: str, precision: str) -> int:
    """The largest batch, halving from ``batch``, whose training memory fits the speed test's share."""
    budget = (device_memory(device) or machine().ram) * BENCH_MEMORY_SHARE
    n = sum(p.numel() for p in build_on_meta(cfg).parameters())
    while batch > 1:
        need = training_memory(cfg, n, batch, seq_len, precision)
        if need["states"] + need["activations"] <= budget:
            break
        batch //= 2
    return batch


_speeds: dict[Any, Speed | None] = {}


def _measure(cfg: ModelConfig, batch: int, seq_len: int, device: str, precision: str) -> Speed | None:
    with _bench_lock:
        try:
            return _time_steps(cfg, batch, seq_len, device, precision)
        except (RuntimeError, MemoryError):
            return None
        finally:
            # The model, optimiser and batch are gone once _time_steps returns: only now can the memory they
            # held on the GPU go back to the system (a training batch can take gigabytes).
            gc.collect()
            _free(device)


def _time_steps(cfg: ModelConfig, batch: int, seq_len: int, device: str, precision: str) -> Speed:
    torch.manual_seed(0)
    net = Transformer(cfg).to(device).train()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler(device) if precision == "fp16" else None
    x = torch.randint(0, cfg.vocab_size, (batch, seq_len), device=device)

    def step() -> float:
        t = time.perf_counter()
        with autocast(device, precision):
            _, loss = net(x, x)
        assert loss is not None
        opt.zero_grad(set_to_none=True)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            opt.step()
        _sync(device)
        return time.perf_counter() - t

    first = step()
    times = [step()]
    budget = time.perf_counter() + 1.5
    while len(times) < 4 and time.perf_counter() < budget:
        times.append(step())
    per_step = sorted(times)[len(times) // 2]

    net.eval()
    with torch.no_grad(), autocast(device, precision):
        t = time.perf_counter()
        net(x, x)
        _sync(device)
        forward = time.perf_counter() - t
        short = x[:1, : min(64, seq_len)]
        t = time.perf_counter()
        for _ in range(3):
            net(short)
        _sync(device)
        token = (time.perf_counter() - t) / 3
    return Speed(per_step, forward, token, max(0.0, first - per_step))


# ==== staying awake ====================================================================================


def keep_awake_method() -> str | None:
    """How this computer can be kept from sleeping, or None if it cannot."""
    if sys.platform == "darwin" and shutil.which("caffeinate"):
        return "caffeinate"
    if sys.platform == "win32":
        return "windows"
    if sys.platform.startswith("linux") and shutil.which("systemd-inhibit"):
        return "systemd-inhibit"
    return None


@contextlib.contextmanager
def keep_awake(enabled: bool) -> Iterator[bool]:
    """Keep the computer from going to sleep while the block runs. Yields whether that worked."""
    method = keep_awake_method() if enabled else None
    proc: subprocess.Popen[bytes] | None = None
    ok = False
    try:
        if method == "caffeinate":
            # -i: no idle sleep, -s: no system sleep while on power, -w: end with this process in any case
            proc = subprocess.Popen(["caffeinate", "-i", "-s", "-w", str(os.getpid())])
            ok = True
        elif method == "systemd-inhibit":
            proc = subprocess.Popen(["systemd-inhibit", "--what=idle:sleep", "--who=Heimgeist",
                                     "--why=Training a model", "--mode=block", "sleep", "infinity"])
            ok = True
        elif method == "windows":
            # ES_CONTINUOUS | ES_SYSTEM_REQUIRED, for the thread that trains
            ok = bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001))  # type: ignore[attr-defined]
    except OSError:
        ok = False
    try:
        yield ok
    finally:
        if proc is not None:
            proc.terminate()
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=3)
        if method == "windows":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)  # type: ignore[attr-defined]
