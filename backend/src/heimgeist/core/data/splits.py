"""Reading prepared splits (train.jsonl, valid.jsonl, test.jsonl: one JSON record per line) without loading them.

A split can hold gigabytes. Where each line begins is found once per version of the file, by scanning for line
breaks, so a record can be read on its own, a page of them shown, or a random sample drawn.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterator
from pathlib import Path

import numpy as np

COPY_WHOLE_BELOW = 1 << 20  # smaller files are copied whole, not sampled

_STARTS: dict[tuple, np.ndarray] = {}
_STARTS_MAX = 4


def line_starts(path: Path) -> np.ndarray:
    """Where each line begins (int64 byte offsets), found once per version of the file."""
    st = path.stat()
    key = (str(path), st.st_mtime_ns, st.st_size)
    if key not in _STARTS:
        found = [np.zeros(1, dtype=np.int64)]
        base = 0
        with path.open("rb") as f:
            while block := f.read(16 << 20):
                found.append(np.flatnonzero(np.frombuffer(block, dtype=np.uint8) == 10).astype(np.int64) + base + 1)
                base += len(block)
        starts = np.concatenate(found)
        while len(_STARTS) >= _STARTS_MAX:
            _STARTS.pop(next(iter(_STARTS)))
        _STARTS[key] = starts[starts < st.st_size]
    return _STARTS[key]


def read_records(path: Path, starts: np.ndarray) -> list[dict]:
    """The records at the given line starts, in that order."""
    out = []
    with path.open("rb") as f:
        for s in starts.tolist():
            f.seek(s)
            line = f.readline()
            if line.strip():
                out.append(json.loads(line))
    return out


def iter_texts(path: Path, field: str = "text") -> Iterator[str]:
    """Every record's text, in file order, one at a time."""
    if not path.is_file():
        return
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)[field]


def sample_records(path: Path, max_chars: int | None = None, max_records: int | None = None, seed: int = 0
                   ) -> list[dict]:
    """A random sample of the records, until ``max_chars`` characters or ``max_records`` records (all of them if
    the file is smaller), in file order."""
    if not path.is_file():
        return []
    starts = line_starts(path)
    order = np.random.default_rng(seed).permutation(len(starts))
    picked: list[int] = []
    chars = 0
    with path.open("rb") as f:
        for i in order.tolist():
            if (max_records is not None and len(picked) >= max_records) or (max_chars is not None
                                                                           and chars >= max_chars):
                break
            f.seek(int(starts[i]))
            line = f.readline()
            if line.strip():
                picked.append(i)
                chars += len(line)  # the JSON line is close enough to the text's length to stop on
    return read_records(path, starts[np.sort(np.array(picked, dtype=np.int64))])


def sample_texts(path: Path, max_chars: int | None = None, max_records: int | None = None, seed: int = 0,
                 field: str = "text") -> list[str]:
    """The texts of ``sample_records``."""
    return [r[field] for r in sample_records(path, max_chars, max_records, seed)]


def copy_sample(src: Path, dst: Path, max_bytes: int, seed: int = 0) -> None:
    """Copy a split, or a random sample of its lines (in file order) if it is larger than ``max_bytes``."""
    size = src.stat().st_size
    if size <= max(max_bytes, COPY_WHOLE_BELOW):
        shutil.copyfile(src, dst)
        return
    starts = line_starts(src)
    ends = np.append(starts[1:], size)
    order = np.random.default_rng(seed).permutation(len(starts))
    keep = order[: int(np.searchsorted(np.cumsum((ends - starts)[order]), max_bytes))]
    tmp = dst.with_name(dst.name + ".part")
    with src.open("rb") as f, tmp.open("wb") as out:
        for i in np.sort(keep).tolist():
            f.seek(int(starts[i]))
            out.write(f.read(int(ends[i] - starts[i])))
    tmp.replace(dst)


SHUFFLE_BUCKET_BYTES = 64 << 20  # a file is shuffled in pieces of about this size, so memory stays small


def shuffle_lines(path: Path, seed: int = 0, bucket_bytes: int = SHUFFLE_BUCKET_BYTES) -> None:
    """Put the lines of a file in a random order (the same one for the same seed), in place.

    A small file is shuffled in memory. A large one in two passes: every line goes to one of several bucket
    files at random, then each bucket is read, shuffled and appended, so only one bucket is in memory at a time.
    """
    if not path.is_file():
        return
    rng = np.random.default_rng(seed)
    size = path.stat().st_size
    tmp = path.with_name(path.name + ".shuffled")

    def shuffled(block: bytes) -> bytes:
        lines = [x for x in block.split(b"\n") if x.strip()]
        return b"".join(lines[i] + b"\n" for i in rng.permutation(len(lines)).tolist())

    if size <= bucket_bytes:
        tmp.write_bytes(shuffled(path.read_bytes()))
        tmp.replace(path)
        return
    n = -(-size // bucket_bytes) * 2  # twice as many as needed: a bucket that gets more than its share still fits
    parts = [path.with_name(f"{path.name}.bucket{i}") for i in range(n)]
    files = [b.open("wb") for b in parts]
    try:
        with path.open("rb") as f:
            draws = rng.integers(n, size=1 << 16)
            used = 0
            for line in f:
                if used == len(draws):
                    draws, used = rng.integers(n, size=1 << 16), 0
                files[int(draws[used])].write(line if line.endswith(b"\n") else line + b"\n")
                used += 1
        for b in files:
            b.close()
        with tmp.open("wb") as out:
            for b in parts:
                out.write(shuffled(b.read_bytes()))
                b.unlink()
        tmp.replace(path)
    finally:
        for b, part in zip(files, parts, strict=True):
            b.close()
            part.unlink(missing_ok=True)
