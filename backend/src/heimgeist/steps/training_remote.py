"""Training on a rented cloud GPU (Hardware: RunPod GPU): which GPU, how long, what it costs.

The GPU list comes from the provider and is kept for a few minutes. Without a connection the list is empty and
the step says so; nothing here may slow the page down or fail it.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

from heimgeist.remote import plugins
from heimgeist.remote.provider import GpuType, ProviderError

REMOTE = "runpod"
LABEL = "RunPod GPU (cloud)"
MEMORY_MARGIN = 1.15  # a GPU is picked only if training needs at most 1/1.15 of its memory
MFU = 0.3  # share of the GPU's 16-bit peak a small transformer reaches; a rough rule
CATALOG_SECONDS = 300.0
# Dense 16-bit tensor throughput in TFLOPS (bfloat16, 32-bit accumulation), from the makers' data sheets.
TFLOPS = {
    "B200": 2250, "H200": 989, "H100": 989, "MI300X": 1307, "A100": 312, "L40S": 362, "RTX 6000 Ada": 364,
    "RTX PRO 6000": 500, "L40": 181, "RTX 5090": 209, "RTX 4090": 165, "A40": 150, "RTX A6000": 155, "A30": 165,
    "RTX A5000": 111, "RTX A4500": 94, "RTX 4000 Ada": 107, "RTX A4000": 77, "L4": 121, "RTX 3090": 71,
    "RTX 2000 Ada": 48,
}

_lock = threading.Lock()
_catalog: tuple[float, str, list[GpuType], str | None] | None = None  # when, datacenter, GPUs, error


def catalog() -> tuple[list[GpuType], str | None]:
    """The GPUs to choose from (in the volume's datacenter), and why the list is empty if it is."""
    global _catalog
    if not plugins.ready():
        return [], "RunPod is not set up yet (Plug-ins → Configure RunPod; missing: " + ", ".join(
            plugins.missing()) + ")."
    settings = plugins.load()
    dc = "" if settings.storage_mode == "direct" else settings.datacenter  # without a volume, any datacenter
    with _lock:
        if _catalog and _catalog[1] == dc and time.monotonic() - _catalog[0] < CATALOG_SECONDS:
            return _catalog[2], _catalog[3]
    try:
        gpus, error = plugins.provider().gpus(dc), None
    except ProviderError as exc:
        gpus, error = [], str(exc)
    with _lock:
        _catalog = (time.monotonic(), dc, gpus, error)
    return gpus, error


def forget_catalog() -> None:
    global _catalog
    with _lock:
        _catalog = None


def label(g: GpuType) -> str:
    return f"{g.name} · {g.memory_gb} GB · ${g.price_per_hour:.2f}/h" + ("" if g.available else " · none free now")


@dataclass(frozen=True)
class Choice:
    gpu: GpuType | None
    auto: bool
    reason: str


def choose(value: str, need_bytes: int | None) -> Choice:
    """The GPU to train on: the one chosen, or the cheapest free one whose memory fits training."""
    gpus, error = catalog()
    if not gpus:
        return Choice(None, value == "auto", error or "RunPod offers no GPU right now.")
    if value != "auto":
        g = next((x for x in gpus if x.id == value), None)
        return Choice(g, False, "Your choice." if g else f"RunPod no longer offers {value}.")
    need_gb = (need_bytes or 0) * MEMORY_MARGIN / 2**30
    fits = [g for g in gpus if g.available and g.memory_gb >= need_gb]
    if not fits:
        return Choice(None, True, f"No GPU free right now has the {need_gb:.0f} GB training needs. A smaller "
                      "batch size helps, or try again later.")
    g = fits[0]  # sorted by price
    return Choice(g, True, f"The cheapest GPU free now whose {g.memory_gb} GB hold the {need_gb:.1f} GB training "
                  "needs, with room to spare.")


def tflops(g: GpuType) -> float | None:
    names = f"{g.name} {g.id}"
    for key in sorted(TFLOPS, key=len, reverse=True):
        if key in names:
            return float(TFLOPS[key])
    return None


def estimate_seconds(g: GpuType, params: int, tokens: int) -> float | None:
    """Training time by the 6·N·D rule: about six operations per parameter and token, forward and backward."""
    peak = tflops(g)
    if peak is None:
        return None
    return 6 * params * tokens / (peak * 1e12 * MFU)
