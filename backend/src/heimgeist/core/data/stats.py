"""Corpus statistics that help with later decisions (tokenizer, sequence length, model size)."""

from __future__ import annotations

import math
import re
import statistics
from collections import Counter
from collections.abc import Sequence

import numpy as np

from heimgeist.core.data.clean import n_words

# A simple, transparent word definition for statistics: letter/digit runs (with inner - or '), or
# single punctuation marks. Tokenization proper is the next step.
WORD_RE = re.compile(r"\w+(?:[-'’]\w+)*|[^\w\s]")

HIST_BIN = 5
HIST_MAX = 150
COVERAGE_POINTS = [100, 250, 500, 1_000, 2_500, 5_000, 10_000, 25_000, 50_000, 100_000]


def length_histogram(lengths: Sequence[int] | np.ndarray, bin_width: int = HIST_BIN,
                     overflow_from: int = HIST_MAX) -> dict:
    """Counts per bin; everything at or above ``overflow_from`` goes into one overflow bin."""
    n_bins = overflow_from // bin_width
    x = np.asarray(lengths, dtype=np.int64)
    counts = np.bincount(np.minimum(x // bin_width, n_bins), minlength=n_bins + 1) if len(x) else np.zeros(
        n_bins + 1, np.int64)
    return {"bin_width": bin_width, "overflow_from": overflow_from, "counts": counts.tolist()}


def auto_histogram(lengths: Sequence[int] | np.ndarray, bins: int = 30) -> dict:
    """Length histogram with a round bin width chosen so that 99% of the values fit in about ``bins`` bins."""
    x = np.asarray(lengths, dtype=np.int64)
    if not len(x):
        return length_histogram(x, 1, 10)
    k = min(len(x) - 1, int(len(x) * 0.99))
    p99 = int(np.partition(x, k)[k])
    raw = max(1.0, p99 / bins)
    mag = 10 ** int(math.log10(raw))
    width = next(m * mag for m in (1, 2, 5, 10) if m * mag >= raw)
    return length_histogram(x, int(width), int(width) * max(1, math.ceil((p99 + 1) / width)))


def language_stats(sentences: list[str]) -> dict:
    lengths = [n_words(s) for s in sentences]
    words: Counter[str] = Counter()
    chars: Counter[str] = Counter()
    for s in sentences:
        words.update(WORD_RE.findall(s))
        chars.update(s)
    del chars[" "]
    running = sum(words.values())
    freqs = sorted(words.values(), reverse=True)
    coverage = []
    acc, i = 0, 0
    for k in COVERAGE_POINTS:
        if k > len(freqs):
            break
        while i < k:
            acc += freqs[i]
            i += 1
        coverage.append({"vocab": k, "coverage": acc / running if running else 0.0})
    coverage.append({"vocab": len(freqs), "coverage": 1.0})
    singletons = sum(1 for f in freqs if f == 1)
    q = statistics.quantiles(lengths, n=100) if len(lengths) >= 2 else [0.0] * 99
    return {
        "sentences": len(sentences),
        "running_words": running,
        "word_types": len(words),
        "singletons": singletons,
        "mean_length": statistics.fmean(lengths) if lengths else 0.0,
        "median_length": statistics.median(lengths) if lengths else 0,
        "p95_length": q[94],
        "max_length": max(lengths, default=0),
        "top_words": words.most_common(25),
        "coverage": coverage,
        "chars": chars.most_common(),
    }
