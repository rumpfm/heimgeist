"""Cleaning and splitting text records. Every filter reports what it removed, so the user can see its effect.

Records are given as arrays with one entry per record: its length in words and the fingerprint of its text
(see ``index.py``). The functions return positions into those arrays, so the same code serves a hundred records
and ten million, and the texts themselves are only read where they are shown.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

EXAMPLES_PER_STAGE = 12
EVAL_OVERLAP_MIN_WORDS = 6


def n_words(s: str) -> int:
    """Words as the user sees them: whitespace-separated (punctuation stays attached)."""
    return len(s.split())


@dataclass
class Stage:
    key: str
    label: str
    help: str
    removed: int = 0
    remaining: int = 0
    example_at: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))  # positions of removed records
    examples: list[list[str]] = field(default_factory=list)  # their texts, filled in where they are shown


@dataclass
class CleaningResult:
    kept: np.ndarray  # positions of the records that remain, in their order
    start: int
    stages: list[Stage]


@dataclass(frozen=True)
class TextCleaning:
    min_words: int = 1
    max_words: int | None = None
    deduplicate: bool = True
    remove_eval_overlap: bool = True
    seed: int = 0


def first_copies(hashes: np.ndarray) -> np.ndarray:
    """True for the first record of each text. The length filters keep or drop all copies of a text together,
    so this holds after them too, and needs computing only once."""
    first = np.zeros(len(hashes), dtype=bool)
    first[np.unique(hashes, return_index=True)[1]] = True
    return first


def groups(hashes: np.ndarray, together: np.ndarray) -> np.ndarray:
    """A group number per record for ``random_split``: records marked ``together`` share one per text, every
    other record has its own."""
    group = np.empty(len(hashes), dtype=np.int64)
    marked = np.flatnonzero(together)
    uniq, inv = np.unique(hashes[marked], return_inverse=True)
    group[marked] = inv
    alone = np.flatnonzero(~together)
    group[alone] = len(uniq) + np.arange(len(alone))
    return group


def clean(words: np.ndarray, hashes: np.ndarray, opts: TextCleaning, eval_hashes: np.ndarray | None = None,
          first: np.ndarray | None = None, in_eval: np.ndarray | None = None) -> CleaningResult:
    """Apply the filters in order, each to what the one before kept. ``eval_hashes`` are the fingerprints of
    the validation and test texts that count for the overlap filter (those of at least
    EVAL_OVERLAP_MIN_WORDS words). ``first`` (see ``first_copies``) and ``in_eval`` (the overlap per record)
    can be given if they are already known: they do not depend on the settings."""
    rng = np.random.default_rng(opts.seed)
    stages: list[Stage] = []
    kept = np.arange(len(words), dtype=np.int64)

    def stage(key: str, label: str, help: str, keep: np.ndarray) -> None:
        nonlocal kept
        removed = kept[~keep]
        n_ex = min(EXAMPLES_PER_STAGE, len(removed))
        stages.append(Stage(key, label, help, removed=len(removed), remaining=int(keep.sum()),
                            example_at=rng.choice(removed, n_ex, replace=False) if n_ex else removed[:0]))
        kept = kept[keep]

    stage("empty", "Empty", "Records where the text is empty: there is nothing to learn from them.",
          words[kept] > 0)
    if opts.min_words > 1:
        stage("too_short", f"Shorter than {opts.min_words} words",
              "Very short records carry little information (often just 'Yes.' or a name).",
              words[kept] >= opts.min_words)
    if opts.max_words is not None:
        stage("too_long", f"Longer than {opts.max_words} words",
              "Very long records are often several texts glued together, and attention cost grows with the "
              "square of the length.",
              words[kept] <= opts.max_words)
    if opts.deduplicate:
        is_first = first if first is not None else first_copies(hashes)
        stage("duplicates", "Duplicates",
              "This exact text is already in the data, in any column or file. Parts in common do not count.",
              is_first[kept])
    if opts.remove_eval_overlap:
        if in_eval is None:
            held_out = eval_hashes if eval_hashes is not None else np.zeros(0, np.uint64)
            in_eval = np.isin(hashes, held_out)
        stage("overlap", "Also in validation/test",
              f"The whole text is identical to a record in validation or test (only texts of at least "
              f"{EVAL_OVERLAP_MIN_WORDS} words). Parts in common do not count.",
              ~in_eval[kept])
    return CleaningResult(kept=kept, start=len(words), stages=stages)


def random_split(n: int, valid_fraction: float, test_fraction: float, seed: int = 0,
                 group: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shuffle positions 0..n-1 and cut them into train, validation and test, each in the original order.
    Positions with the same ``group`` number (see ``groups``; numbers may have gaps) land in the same part."""
    n_valid, n_test = round(n * valid_fraction), round(n * test_fraction)
    if n_valid + n_test >= n:
        raise ValueError(f"Validation and test would use up all {n} records.")
    if group is None:
        group = np.arange(n)
    n_groups = int(group.max()) + 1 if n else 0
    sizes = np.bincount(group, minlength=n_groups)
    order = np.random.default_rng(seed).permutation(n_groups)
    part = np.zeros(n_groups, dtype=np.int8)
    v = t = 0
    # Greedy, in shuffled order: a group goes to validation if it fits there, else to test if it fits there.
    # Stops once both are full, so the loop runs over the held-out share only.
    for g, size in zip(order.tolist(), sizes[order].tolist(), strict=True):
        if not size:
            continue
        if v + size <= n_valid:
            part[g], v = 1, v + size
        elif t + size <= n_test:
            part[g], t = 2, t + size
        if v == n_valid and t == n_test:
            break
    of = part[group]
    return np.flatnonzero(of == 0), np.flatnonzero(of == 1), np.flatnonzero(of == 2)


def subsample(n: int, k: int | None, seed: int = 0) -> np.ndarray:
    """Positions of a random sample of ``k`` of 0..n-1, in their original order (all if ``k`` is None)."""
    if k is None or k >= n:
        return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n, k, replace=False))
