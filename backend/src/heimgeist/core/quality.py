"""Measures of what a model writes and of the text it is tested on, beyond the loss.

Passages are runs of ``n`` words, where a word is any run of characters between spaces, tabs or line breaks
(as in the data step). A passage "occurs in the training text" if the same ``n`` words, in the same order and
spelled the same, occur in one training record. Passages never span two records.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

WORD_RE = re.compile(r"\S+")
_PRIME = np.uint64(0x9E3779B97F4A7C15)  # an odd 64-bit constant: mixes word ids into a passage hash


def words(text: str) -> list[str]:
    return text.split()


def word_spans(text: str) -> list[tuple[int, int]]:
    """Character start and end of every word."""
    return [(m.start(), m.end()) for m in WORD_RE.finditer(text)]


class PassageIndex:
    """All passages of ``n`` words in a set of texts, for fast "does this occur?" questions.

    Words become integer ids and each passage a 64-bit hash of its ids, kept in a sorted array: about 8 bytes per
    word of text. Two different passages sharing a hash is possible but vanishingly rare.
    """

    def __init__(self, texts: Iterable[str], n: int, max_words: int | None = None):
        self.n = n
        self.vocab: dict[str, int] = {}
        self.words = 0
        self.texts = 0
        self.complete = True  # False if max_words stopped the reading early
        chunks: list[np.ndarray] = []
        for t in texts:
            ws = words(t)
            if max_words is not None and self.words + len(ws) > max_words:
                self.complete = False
                break
            self.words += len(ws)
            self.texts += 1
            if len(ws) >= n:
                chunks.append(self._hashes(self._ids(ws, grow=True)))
        self.hashes = np.unique(np.concatenate(chunks)) if chunks else np.empty(0, dtype=np.uint64)

    def _ids(self, ws: list[str], grow: bool) -> np.ndarray:
        out = np.empty(len(ws), dtype=np.uint64)
        for i, w in enumerate(ws):
            idx = self.vocab.get(w)
            if idx is None:
                if grow:
                    idx = self.vocab[w] = len(self.vocab) + 1
                else:
                    idx = 0  # a word the index never saw: no passage with it can occur
            out[i] = idx
        return out

    def _hashes(self, ids: np.ndarray) -> np.ndarray:
        """One hash per passage: ids[i]·P^(n−1) + … + ids[i+n−1], with 64-bit wrap-around."""
        count = len(ids) - self.n + 1
        h = np.zeros(count, dtype=np.uint64)
        with np.errstate(over="ignore"):
            for k in range(self.n):
                h = h * _PRIME + ids[k : k + count]
        return h

    def seen(self, ws: list[str]) -> np.ndarray:
        """For every passage of ``ws`` (one per start position), whether it occurs in the indexed texts."""
        if len(ws) < self.n or not len(self.hashes):
            return np.zeros(max(0, len(ws) - self.n + 1), dtype=bool)
        ids = self._ids(ws, grow=False)
        h = self._hashes(ids)
        known = np.ones(len(h), dtype=bool)
        if (ids == 0).any():  # passages with an unknown word cannot occur
            unknown = np.concatenate([[0], np.cumsum(ids == 0)])
            known = (unknown[self.n :] - unknown[: len(h)]) == 0
        pos = np.searchsorted(self.hashes, h)
        pos = np.minimum(pos, len(self.hashes) - 1)
        return known & (self.hashes[pos] == h)


@dataclass
class Copied:
    passages: int  # passages of n words in the text
    seen: int  # of them, occurring in the training text
    spans: list[tuple[int, int]]  # character ranges covered by such passages, merged

    @property
    def share(self) -> float:
        return self.seen / self.passages if self.passages else 0.0


def copied(text: str, index: PassageIndex) -> Copied:
    """Which parts of a text occur word for word in the indexed texts."""
    ws_spans = word_spans(text)
    ws = [text[a:b] for a, b in ws_spans]
    hits = index.seen(ws)
    spans: list[tuple[int, int]] = []
    for i in np.flatnonzero(hits):
        start, end = ws_spans[i][0], ws_spans[i + index.n - 1][1]
        if spans and start <= spans[-1][1] + 1:
            spans[-1] = (spans[-1][0], max(spans[-1][1], end))
        else:
            spans.append((start, end))
    return Copied(len(hits), int(hits.sum()), spans)


def repetition(ws: list[str], n: int = 4) -> float:
    """Share of passages of n words that repeat an earlier passage of the same text (0: no repeats)."""
    grams = [tuple(ws[i : i + n]) for i in range(len(ws) - n + 1)]
    return 1 - len(set(grams)) / len(grams) if grams else 0.0


def variety(texts: list[list[str]]) -> float:
    """Different word pairs divided by all word pairs, over all texts together (Li et al., 2016: distinct-2)."""
    pairs = [(a, b) for ws in texts for a, b in zip(ws, ws[1:], strict=False)]
    return len(set(pairs)) / len(pairs) if pairs else 0.0
