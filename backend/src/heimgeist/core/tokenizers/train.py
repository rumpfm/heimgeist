"""Learning a vocabulary from word counts, for each algorithm, written out step by step.

All trainers receive ``Counter[word -> frequency]`` (see ``text.word_counts``): training on the
distinct words weighted by how often they occur is much faster than reading the text again.
"""

from __future__ import annotations

import heapq
import math
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass

from heimgeist.core.progress import Progress, no_progress
from heimgeist.core.tokenizers.model import BYTE_TO_CHAR, CONT, SPECIALS, Algorithm, Tokenizer, word_to_bytes
from heimgeist.core.tokenizers.text import SPACE, Normalizer, char_counts

MIN_PAIR_COUNT = 2  # a merge must be seen at least this often to be worth a token
UNIGRAM_MAX_PIECE = 12
UNIGRAM_SHRINK = 0.75  # keep this share of the pieces in each pruning round


@dataclass
class TrainOptions:
    algorithm: Algorithm
    vocab_size: int
    min_frequency: int = 2
    normalizer: Normalizer = Normalizer()


def train(words: Counter[str], opts: TrainOptions, progress: Progress = no_progress) -> Tokenizer:
    match opts.algorithm:
        case "char":
            return train_char(words, opts)
        case "word":
            return train_word(words, opts)
        case "bpe" | "byte_bpe":
            return train_bpe(words, opts, progress)
        case "wordpiece":
            return train_wordpiece(words, opts, progress)
        case "unigram":
            return train_unigram(words, opts, progress)
    raise ValueError(opts.algorithm)


def alphabet(words: Counter[str], min_frequency: int) -> list[str]:
    """Characters frequent enough to get their own token, most frequent first."""
    chars = char_counts(words)
    return [c for c, n in sorted(chars.items(), key=lambda x: (-x[1], x[0])) if n >= min_frequency]


def train_char(words: Counter[str], opts: TrainOptions) -> Tokenizer:
    return Tokenizer("char", opts.normalizer, SPECIALS + alphabet(words, opts.min_frequency))


def train_word(words: Counter[str], opts: TrainOptions) -> Tokenizer:
    room = max(0, opts.vocab_size - len(SPECIALS))
    ranked = sorted(words.items(), key=lambda x: (-x[1], x[0]))
    vocab = [w for w, n in ranked[:room] if n >= opts.min_frequency]
    return Tokenizer("word", opts.normalizer, SPECIALS + vocab)


# ==== merge-based: BPE, byte-level BPE, WordPiece =================================================


class _Merger:
    """Words as lists of symbol ids, with pair counts kept up to date while merging.

    Recounting all pairs after every merge would take hours on a real corpus; instead only the words
    that contain the merged pair are updated.
    """

    def __init__(self, words: list[list[str]], freqs: list[int]) -> None:
        self.strings: list[str] = []
        self.index: dict[str, int] = {}
        self.words = [[self.sym(s) for s in w] for w in words]
        self.freqs = freqs
        self.pair_count: dict[tuple[int, int], int] = defaultdict(int)
        self.where: dict[tuple[int, int], set[int]] = defaultdict(set)
        self.sym_count: dict[int, int] = defaultdict(int)
        for wi, syms in enumerate(self.words):
            f = freqs[wi]
            for s in syms:
                self.sym_count[s] += f
            for p in zip(syms, syms[1:], strict=False):
                self.pair_count[p] += f
                self.where[p].add(wi)

    def sym(self, s: str) -> int:
        i = self.index.get(s)
        if i is None:
            i = self.index[s] = len(self.strings)
            self.strings.append(s)
        return i

    def merge(self, a: int, b: int, joined: str) -> tuple[int, set[tuple[int, int]]]:
        """Replace every a,b by the new symbol; return it and the pairs that now contain it."""
        new = self.sym(joined)
        touched: set[tuple[int, int]] = set()
        for wi in list(self.where[(a, b)]):
            syms, f = self.words[wi], self.freqs[wi]
            old_pairs = list(zip(syms, syms[1:], strict=False))
            out, i, n = [], 0, len(syms)
            while i < n:
                if i + 1 < n and syms[i] == a and syms[i + 1] == b:
                    out.append(new)
                    self.sym_count[a] -= f
                    self.sym_count[b] -= f
                    self.sym_count[new] += f
                    i += 2
                else:
                    out.append(syms[i])
                    i += 1
            self.words[wi] = out
            for p in old_pairs:
                self.pair_count[p] -= f
            new_pairs = list(zip(out, out[1:], strict=False))
            for p in set(old_pairs) - set(new_pairs):
                self.where[p].discard(wi)
            for p in new_pairs:
                self.pair_count[p] += f
                self.where[p].add(wi)
                if new in p:
                    touched.add(p)
        self.pair_count.pop((a, b), None)
        self.where.pop((a, b), None)
        return new, touched


def _bpe_symbols(word: str, byte_level: bool, known: set[str]) -> list[str]:
    if byte_level:
        return list(word_to_bytes(word))
    return list(word) if all(c in known for c in word) else []  # words with rare characters are left out


def train_bpe(words: Counter[str], opts: TrainOptions, progress: Progress = no_progress) -> Tokenizer:
    """Byte-pair encoding: start from single characters (or bytes) and repeatedly merge the most frequent
    neighbouring pair into a new token, until the vocabulary is full."""
    byte_level = opts.algorithm == "byte_bpe"
    base = list(BYTE_TO_CHAR.values()) if byte_level else alphabet(words, opts.min_frequency)
    known = set(base)
    items = [(syms, n) for w, n in words.items() if len(syms := _bpe_symbols(w, byte_level, known)) > 1]
    m = _Merger([s for s, _ in items], [n for _, n in items])
    n_merges = max(0, opts.vocab_size - len(SPECIALS) - len(base))

    heap = [(-c, m.strings[a], m.strings[b], a, b) for (a, b), c in m.pair_count.items()]
    heapq.heapify(heap)
    merges: list[tuple[str, str]] = []
    vocab = SPECIALS + base
    seen = set(vocab)
    while len(merges) < n_merges and heap:
        negc, sa, sb, a, b = heapq.heappop(heap)
        c = m.pair_count.get((a, b), 0)
        if c != -negc:  # outdated entry: the count went down since it was pushed
            if c > 0:
                heapq.heappush(heap, (-c, sa, sb, a, b))
            continue
        if c < MIN_PAIR_COUNT:
            break
        joined = sa + sb
        merges.append((sa, sb))
        if joined not in seen:
            vocab.append(joined)
            seen.add(joined)
        _, touched = m.merge(a, b, joined)
        for p in touched:
            if m.pair_count[p] > 0:
                heapq.heappush(heap, (-m.pair_count[p], m.strings[p[0]], m.strings[p[1]], p[0], p[1]))
        if len(merges) % 200 == 0:
            progress(len(merges) / max(1, n_merges), f"Learned {len(merges):,} of {n_merges:,} merges")
    return Tokenizer(opts.algorithm, opts.normalizer, vocab, merges=merges)


def _wp_join(a: str, b: str) -> str:
    return a + b[len(CONT) :]


def train_wordpiece(words: Counter[str], opts: TrainOptions, progress: Progress = no_progress) -> Tokenizer:
    """WordPiece: like BPE, but it merges the pair that makes the training words most likely, not simply the
    most frequent one: count(ab) * log(count(ab) * N / (count(a) * count(b))). Pairs whose parts appear together
    much more often than by chance win. Pieces that continue a word are marked with ##; words are split
    greedily, longest known piece first."""
    chars = alphabet(words, opts.min_frequency)
    known = set(chars)
    items = []
    starts: Counter[str] = Counter()
    for w, n in words.items():
        if not all(c in known for c in w):
            continue
        # The space marker belongs to the first letter: "▁word" starts as ▁w ##o ##r ##d.
        k = 2 if w.startswith(SPACE) and len(w) > 1 else 1
        syms = [w[:k]] + [CONT + c for c in w[k:]]
        starts[syms[0]] += n
        if len(syms) > 1:
            items.append((syms, n))
    base = chars + sorted((s for s in starts if s not in known), key=lambda s: (-starts[s], s))
    base += [CONT + c for c in chars]
    m = _Merger([s for s, _ in items], [n for _, n in items])
    n_merges = max(0, opts.vocab_size - len(SPECIALS) - len(base))

    pairs_of: dict[int, set[tuple[int, int]]] = defaultdict(set)
    for p in m.pair_count:
        pairs_of[p[0]].add(p)
        pairs_of[p[1]].add(p)

    total = sum(m.sym_count.values())

    def score(p: tuple[int, int]) -> float:
        # Gain in log-likelihood of the training words from merging the pair (with the total kept fixed):
        # frequent pairs whose parts occur together more often than chance score highest.
        c = m.pair_count[p]
        return c * math.log(c * total / (m.sym_count[p[0]] * m.sym_count[p[1]]))

    def entry(p: tuple[int, int]) -> tuple[float, str, str, int, int]:
        return (-score(p), m.strings[p[0]], m.strings[p[1]], p[0], p[1])

    heap = [entry(p) for p, c in m.pair_count.items() if c >= MIN_PAIR_COUNT]
    heapq.heapify(heap)
    merges: list[tuple[str, str]] = []
    vocab = SPECIALS + base
    seen = set(vocab)
    while len(merges) < n_merges and heap:
        negs, sa, sb, a, b = heapq.heappop(heap)
        c = m.pair_count.get((a, b), 0)
        if c < MIN_PAIR_COUNT:
            continue
        if score((a, b)) != -negs:
            heapq.heappush(heap, entry((a, b)))
            continue
        joined = _wp_join(sa, sb)
        merges.append((sa, sb))
        if joined not in seen:
            vocab.append(joined)
            seen.add(joined)
        new, touched = m.merge(a, b, joined)
        for p in touched:
            pairs_of[p[0]].add(p)
            pairs_of[p[1]].add(p)
        # a and b now occur less often on their own, so every pair containing them scores higher.
        for s in (a, b, new):
            live = {p for p in pairs_of[s] if m.pair_count.get(p, 0) >= MIN_PAIR_COUNT}
            pairs_of[s] = live
            for p in live:
                heapq.heappush(heap, entry(p))
        if len(merges) % 200 == 0:
            progress(len(merges) / max(1, n_merges), f"Learned {len(merges):,} of {n_merges:,} pieces")
    return Tokenizer("wordpiece", opts.normalizer, vocab, merges=merges)


# ==== Unigram language model ======================================================================


def _viterbi_counts(
    words: list[tuple[str, int]], logp: dict[str, float], count: Callable[[str, int], None]
) -> float:
    """Split every word in its most probable way, call count(piece, freq) for each piece; returns log-likelihood."""
    total = 0.0
    for w, f in words:
        n = len(w)
        best = [0.0] + [-math.inf] * n
        back = [0] * (n + 1)
        for end in range(1, n + 1):
            be = -math.inf
            bs = 0
            for start in range(max(0, end - UNIGRAM_MAX_PIECE), end):
                s = logp.get(w[start:end])
                if s is not None:
                    v = best[start] + s
                    if v > be:
                        be, bs = v, start
            best[end], back[end] = be, bs
        if best[n] == -math.inf:
            continue
        total += f * best[n]
        end = n
        while end > 0:
            count(w[back[end] : end], f)
            end = back[end]
    return total


def _best_without(piece: str, logp: dict[str, float]) -> float:
    """Log-probability of the best split of `piece` that does not use `piece` itself."""
    n = len(piece)
    best = [0.0] + [-math.inf] * n
    for end in range(1, n + 1):
        for start in range(max(0, end - UNIGRAM_MAX_PIECE), end):
            if start == 0 and end == n:
                continue
            s = logp.get(piece[start:end])
            if s is not None and best[start] + s > best[end]:
                best[end] = best[start] + s
    return best[n]


def train_unigram(words: Counter[str], opts: TrainOptions, progress: Progress = no_progress) -> Tokenizer:
    """Unigram: start with many candidate pieces, give each a probability, and repeatedly drop the pieces
    whose loss hurts the likelihood of the training words least. Words are split in their most probable way."""
    chars = alphabet(words, opts.min_frequency)
    known = set(chars)
    usable = [(w, n) for w, n in words.items() if all(c in known for c in w)]
    progress(0.0, "Collecting candidate pieces…")
    subs: Counter[str] = Counter()
    for w, f in usable:
        if f < 2:
            continue  # candidates come from repeated words; rare words are split into them later
        n = len(w)
        for i in range(n):
            for j in range(i + 2, min(n, i + UNIGRAM_MAX_PIECE) + 1):
                subs[w[i:j]] += f
    target = max(len(chars) + 1, opts.vocab_size - len(SPECIALS))
    seed_size = min(len(subs), max(8 * target, 20_000))
    seeds = sorted(subs.items(), key=lambda x: (-x[1] * len(x[0]), x[0]))[:seed_size]
    del subs
    char_counts_ = char_counts(Counter(dict(usable)))
    freq: dict[str, float] = {c: float(char_counts_[c]) for c in chars}
    freq.update((s, float(n)) for s, n in seeds)
    logp = _normalise(freq)
    # EM on the repeated words (enough to rank the pieces); single occurrences add little but cost a lot.
    train_words = [(w, n) for w, n in usable if n >= 2] or usable

    def em_step() -> dict[str, float]:
        counts: dict[str, float] = defaultdict(float)

        def add(p: str, f: int) -> None:
            counts[p] += f

        _viterbi_counts(train_words, logp, add)
        return counts

    rounds = max(1, math.ceil(math.log(max(1, len(logp)) / target) / math.log(1 / UNIGRAM_SHRINK)) + 1)
    r = 0
    while True:
        counts = em_step()
        for c in chars:  # every character stays, so every word can still be split
            counts.setdefault(c, 0.5)
        logp = _normalise({p: c for p, c in counts.items() if c > 0})
        r += 1
        progress(min(0.95, r / (rounds + 1)), f"Pruning: {len(logp):,} pieces, aiming for {target:,}")
        if len(logp) <= target:
            break
        # The loss of a piece: how much less likely the words become if it is replaced by its best split.
        loss = {}
        for p, lp in logp.items():
            if len(p) == 1:
                continue
            alt = _best_without(p, logp)
            loss[p] = counts.get(p, 0.0) * (lp - alt)
        keep_n = max(target, int(len(logp) * UNIGRAM_SHRINK))
        removable = sorted(loss, key=lambda p: (loss[p], p))
        drop = set(removable[: len(logp) - keep_n])
        logp = _normalise({p: math.exp(v) for p, v in logp.items() if p not in drop})
    pieces = sorted(logp, key=lambda p: (-logp[p], p))
    scores = {p: round(logp[p], 4) for p in pieces}
    return Tokenizer("unigram", opts.normalizer, SPECIALS + pieces, scores=scores)


def _normalise(freq: dict[str, float]) -> dict[str, float]:
    total = sum(freq.values())
    return {p: math.log(c / total) for p, c in freq.items()}
