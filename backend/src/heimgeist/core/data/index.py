"""An index of the records in JSON Lines files, built in one streaming pass, so that large files never sit in memory.

A record is one filled value of one column in one row. For every record the index keeps its row, its column, its
length in words and characters, and a 64-bit fingerprint of its text; for every row, where it starts in its file.
Everything the dataset page shows while settings change (counts, cleaning, splits, length histogram) is computed
from these numbers. Texts are read only where they are shown or written: examples, previews and preparing.

Each file gets its own index, saved in the uploads folder (``.index/``) under the file's size and modification
time, so it is built once per version of the file. Large files are read by several processes at once.

Values are turned into text as the table reader does (see ``table.py``): missing markers such as "" or "null"
are empty, whole numbers in numeric fields lose their ".0", and spaces and line breaks at the start and end of
a text are removed. Field types are taken from the first lines.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import sys
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from heimgeist.core.conversation import messages_text, normalize_messages
from heimgeist.core.data.formats import (
    MAX_WARNED_LINES,
    SPLIT_NAMES,
    Format,
    FormatError,
    detect_format,
    nested_warning,
    split_from_filename,
)
from heimgeist.core.data.table import Table, _is_missing, _to_float, infer_column, json_value

INDEX_VERSION = 3  # raise when the saved layout or the text rules change: older index files are rebuilt
INDEX_DIR = ".index"
SAMPLE_ROWS = 5_000  # rows read first to decide the column types
EXAMPLE_ROWS = 2_000  # a column's example value comes from its first rows
CHUNK_BYTES = 32 << 20  # JSON Lines files are cut into parts of this size, one process each
PARALLEL_FROM = 64 << 20  # smaller files are read in one go: starting processes would cost more than it saves
WAIT_SECONDS = 1.0  # a request waits this long for a new index before it reports "reading" instead

SPLIT_CODES = {"train": 0, "valid": 1, "test": 2}
SPLIT_UNKNOWN = 3  # a split column whose value is missing or not a known split name


# ==== text of a value ===============================================================================


def cell_text(v: Any, kind: str) -> str:
    """The text a value gives as a record; "" if it is missing."""
    if v is None:
        return ""
    if isinstance(v, dict | list):
        v = json.dumps(v, ensure_ascii=False)
    if kind == "numeric":
        x = _to_float(v)
        if x is None or math.isnan(x):
            return ""
        return str(int(x)) if x.is_integer() else str(x)
    if _is_missing(v):
        return ""
    return str(v).strip()


def fingerprint(text: str) -> int:
    """64 bits of a hash of the text: equal texts give equal numbers, different texts almost never do (for
    10 million different texts the chance of any two sharing one is about 3 in a million)."""
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "little")


def _split_code(v: Any) -> int:
    key = str(v).strip() if v is not None else None
    return SPLIT_CODES[key] if key in SPLIT_NAMES else SPLIT_UNKNOWN


# ==== one file ======================================================================================


@dataclass
class FileIndex:
    path: Path
    format: Format
    columns: list[str]  # data columns in order of first appearance (without "split")
    kinds: dict[str, str]  # including "split" if the file has that column
    row_offset: np.ndarray  # int64: where each row starts in the file
    row_split: np.ndarray | None  # int8 per row from a "split" column (SPLIT_CODES / SPLIT_UNKNOWN)
    cell_row: np.ndarray  # int64
    cell_col: np.ndarray  # int16, into ``columns``
    cell_words: np.ndarray  # int32: str.split() words
    cell_chars: np.ndarray  # int32
    cell_hash: np.ndarray  # uint64
    cell_turn_words: np.ndarray  # int32: for a list of messages the words of its turns, else as cell_words
    cell_turn_chars: np.ndarray  # int32: the same for characters
    examples: list[str | None]  # per column
    warnings: list[str] = field(default_factory=list)

    @property
    def n_rows(self) -> int:
        return len(self.row_offset)


class _Cells:
    """Collects the records of a part of a file."""

    def __init__(self) -> None:
        self.row: list[int] = []
        self.col: list[int] = []
        self.words: list[int] = []
        self.chars: list[int] = []
        self.turn_words: list[int] = []
        self.turn_chars: list[int] = []
        self.hash: list[int] = []
        self.names: list[str] = []
        self.ids: dict[str, int] = {}
        self.examples: dict[str, str] = {}

    def add(self, row: int, name: str, text: str, value: Any = None) -> None:
        """``value`` is the value as read from JSON: a list of messages is also measured by its turns."""
        ci = self.ids.get(name)
        if ci is None:
            ci = self.ids[name] = len(self.names)
            self.names.append(name)
        self.row.append(row)
        self.col.append(ci)
        words, chars = len(text.split()), len(text)
        self.words.append(words)
        self.chars.append(chars)
        turns = normalize_messages(value) if isinstance(value, list) else None
        if turns:
            words = sum(len(m["content"].split()) for m in turns)
            chars = len(messages_text(turns))
        self.turn_words.append(words)
        self.turn_chars.append(chars)
        self.hash.append(fingerprint(text))
        if row < EXAMPLE_ROWS and name not in self.examples:
            self.examples[name] = text

    def arrays(self) -> dict[str, Any]:
        return {
            "row": np.array(self.row, dtype=np.int64),
            "col": np.array(self.col, dtype=np.int16),
            "words": np.array(self.words, dtype=np.int32),
            "chars": np.array(self.chars, dtype=np.int32),
            "turn_words": np.array(self.turn_words, dtype=np.int32),
            "turn_chars": np.array(self.turn_chars, dtype=np.int32),
            "hash": np.array(self.hash, dtype=np.uint64),
            "names": self.names,
            "examples": self.examples,
        }


# ---- JSON Lines -------------------------------------------------------------------------------------


def _jsonl_kinds(path: Path) -> dict[str, str]:
    """Column types from the first rows, decided as the table reader decides them."""
    values: dict[str, list[Any]] = {}
    n = 0
    with path.open("rb") as f:
        for line in f:
            if n >= SAMPLE_ROWS:
                break
            try:
                obj = json.loads(line) if line.strip() else None
            except ValueError:
                continue
            if not isinstance(obj, dict):
                continue
            for k in obj:
                values.setdefault(k, [None] * n)
            for k, col in values.items():
                v = obj.get(k)
                col.append(json.dumps(v, ensure_ascii=False) if isinstance(v, dict | list) else v)
            n += 1
    return {k: infer_column(k, col, [])[0] for k, col in values.items()}


def _scan_jsonl_part(path: str, start: int, end: int, kinds: dict[str, str]) -> dict[str, Any]:
    """The rows whose line starts in [start, end). Runs in a worker process for large files."""
    cells = _Cells()
    offsets: list[int] = []
    splits: list[int] = []
    has_split = False
    bad: list[int] = []
    n_bad = 0
    nested: set[str] = set()
    not_utf8: int | None = None
    lines = 0
    with open(path, "rb") as f:
        if start:
            f.seek(start - 1)
            f.readline()  # the rest of the line that began before this part
        pos = f.tell()
        while pos < end:
            line = f.readline()
            if not line:
                break
            off, pos = pos, pos + len(line)
            lines += 1
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except UnicodeDecodeError:
                if not_utf8 is None:
                    not_utf8 = lines
                continue
            except ValueError:
                obj = None
            if not isinstance(obj, dict):
                n_bad += 1
                if len(bad) < MAX_WARNED_LINES:
                    bad.append(lines)
                continue
            row = len(offsets)
            offsets.append(off)
            split = SPLIT_UNKNOWN
            for k, v in obj.items():
                if k == "split":
                    has_split, split = True, _split_code(v)
                    continue
                if isinstance(v, dict | list):
                    nested.add(k)
                text = cell_text(v, kinds.get(k, "text"))
                if text:
                    cells.add(row, k, text, v)
            splits.append(split)
    return {
        **cells.arrays(),
        "offsets": np.array(offsets, dtype=np.int64),
        "splits": np.array(splits, dtype=np.int8) if has_split else None,
        "bad": bad,
        "n_bad": n_bad,
        "nested": sorted(nested),
        "not_utf8": not_utf8,
        "lines": lines,
    }


def _parts(size: int) -> list[tuple[int, int]]:
    n = max(1, math.ceil(size / CHUNK_BYTES))
    bounds = [round(i * size / n) for i in range(n + 1)]
    return list(zip(bounds, bounds[1:], strict=False))


def _workers() -> int:
    if getattr(sys, "frozen", False):  # a packaged app cannot start Python worker processes the usual way
        return 1
    return max(1, (os.cpu_count() or 2) - 1)


def _index_jsonl(path: Path, progress: Callable[[float], None]) -> FileIndex:
    size = path.stat().st_size
    with path.open("rb") as f:
        head = f.read(4096).lstrip(b"\xef\xbb\xbf \t\r\n")
    if head.startswith(b"["):
        raise FormatError(
            f"{path.name} is a JSON array, not JSON Lines. Write one object per line instead, e.g. "
            '{"text": "…"}, without the surrounding [ ] and without commas between the lines.'
        )
    kinds = _jsonl_kinds(path)
    parts = _parts(size)
    results: list[dict[str, Any] | None] = [None] * len(parts)
    workers = min(_workers(), len(parts)) if size >= PARALLEL_FROM else 1
    done = 0
    if workers > 1:
        try:
            import multiprocessing as mp

            with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
                futures = {pool.submit(_scan_jsonl_part, str(path), a, b, kinds): i for i, (a, b) in enumerate(parts)}
                for fut in as_completed(futures):
                    i = futures[fut]
                    results[i] = fut.result()
                    done += parts[i][1] - parts[i][0]
                    progress(done / max(1, size))
        except (OSError, RuntimeError):  # no worker processes here: read in this process instead
            results = [None] * len(parts)
            done = 0
    for i, (a, b) in enumerate(parts):
        if results[i] is None:
            results[i] = _scan_jsonl_part(str(path), a, b, kinds)
            done += b - a
            progress(done / max(1, size))
    return _merge_jsonl(path, kinds, [r for r in results if r is not None])


def _merge_jsonl(path: Path, kinds: dict[str, str], parts: list[dict[str, Any]]) -> FileIndex:
    names: list[str] = []
    ids: dict[str, int] = {}
    rows, cols, words, chars, hashes, offsets, splits = [], [], [], [], [], [], []
    turn_words, turn_chars = [], []
    examples: dict[str, str] = {}
    bad: list[int] = []
    n_bad = 0
    nested: list[str] = []
    line_base = row_base = 0
    any_split = any(p["splits"] is not None for p in parts)
    for p in parts:
        if p["not_utf8"] is not None:
            raise FormatError(
                f"{path.name} is not UTF-8 (first invalid byte in line {line_base + p['not_utf8']}). Save it as "
                "UTF-8 and upload it again: most editors offer this under 'Save as' → 'Encoding'."
            )
        remap = np.array([ids.setdefault(n, len(ids)) for n in p["names"]], dtype=np.int16)
        for n in p["names"]:
            if n not in names:
                names.append(n)
        rows.append(p["row"] + row_base)
        cols.append(remap[p["col"]] if len(p["col"]) else p["col"])
        words.append(p["words"])
        chars.append(p["chars"])
        turn_words.append(p["turn_words"])
        turn_chars.append(p["turn_chars"])
        hashes.append(p["hash"])
        offsets.append(p["offsets"])
        n = len(p["offsets"])
        splits.append(p["splits"] if p["splits"] is not None else np.full(n, SPLIT_UNKNOWN, dtype=np.int8))
        if row_base < EXAMPLE_ROWS:
            for k, v in p["examples"].items():
                examples.setdefault(k, v)
        bad += [line_base + x for x in p["bad"]]
        n_bad += p["n_bad"]
        nested += [k for k in p["nested"] if k not in nested]
        line_base += p["lines"]
        row_base += n
    if n_bad and not row_base:
        raise FormatError(
            f"{path.name} has no line with a JSON object. Each line must be one complete object, e.g. "
            '{"text": "…"}; a JSON array or an object spread over several lines is not JSON Lines.'
        )
    warnings = []
    if n_bad:
        shown = ", ".join(map(str, bad[:MAX_WARNED_LINES])) + (" …" if n_bad > MAX_WARNED_LINES else "")
        warnings.append(f"{n_bad} line(s) of {path.name} are not JSON objects and were skipped: line {shown}.")
    if nested:
        warnings.append(nested_warning(nested))
    all_kinds = {n: (kinds.get(n, "text") if kinds.get(n) != "empty" else "text") for n in names}
    for n, k in kinds.items():
        all_kinds.setdefault(n, k)
    if any_split:
        all_kinds["split"] = "text"
    columns = [n for n in kinds if n != "split"] + [n for n in names if n not in kinds]
    order = {n: i for i, n in enumerate(columns)}
    to_columns = np.array([order[n] for n in names], dtype=np.int16)
    cat = np.concatenate
    col = cat(cols) if cols else np.zeros(0, np.int16)
    return FileIndex(
        path=path, format="jsonl", columns=columns, kinds={n: all_kinds[n] for n in [*columns, *(
            ["split"] if any_split else [])]},
        row_offset=cat(offsets) if offsets else np.zeros(0, np.int64),
        row_split=cat(splits) if any_split else None,
        cell_row=cat(rows) if rows else np.zeros(0, np.int64),
        cell_col=to_columns[col] if len(col) else col,
        cell_words=cat(words) if words else np.zeros(0, np.int32),
        cell_chars=cat(chars) if chars else np.zeros(0, np.int32),
        cell_turn_words=cat(turn_words) if turn_words else np.zeros(0, np.int32),
        cell_turn_chars=cat(turn_chars) if turn_chars else np.zeros(0, np.int32),
        cell_hash=cat(hashes) if hashes else np.zeros(0, np.uint64),
        examples=[examples.get(n) for n in columns],
        warnings=warnings,
    )


# ---- saving -------------------------------------------------------------------------------------------


def _signature(path: Path) -> str:
    st = path.stat()
    return f"{st.st_size}-{st.st_mtime_ns}-v{INDEX_VERSION}"


def _index_path(path: Path) -> Path:
    return path.parent / INDEX_DIR / f"{path.name}.{_signature(path)}.npz"


def _save(ix: FileIndex, target: Path) -> None:
    target.parent.mkdir(exist_ok=True)
    for old in target.parent.glob(f"{ix.path.name}.*.npz"):  # earlier versions of the same file
        old.unlink(missing_ok=True)
    meta = {"format": ix.format, "columns": ix.columns, "kinds": ix.kinds, "examples": ix.examples,
            "warnings": ix.warnings}
    tmp = target.with_name(target.name + ".part")
    with tmp.open("wb") as f:
        np.savez(
            f, meta=np.array(json.dumps(meta, ensure_ascii=False)), row_offset=ix.row_offset,
            row_split=ix.row_split if ix.row_split is not None else np.zeros(0, np.int8),
            has_split=np.array(ix.row_split is not None), cell_row=ix.cell_row, cell_col=ix.cell_col,
            cell_words=ix.cell_words, cell_chars=ix.cell_chars, cell_hash=ix.cell_hash,
            cell_turn_words=ix.cell_turn_words, cell_turn_chars=ix.cell_turn_chars,
        )
    tmp.replace(target)


def _load(path: Path, source: Path) -> FileIndex:
    with np.load(source) as z:
        meta = json.loads(str(z["meta"]))
        return FileIndex(
            path=path, format=meta["format"], columns=meta["columns"], kinds=meta["kinds"],
            row_offset=z["row_offset"], row_split=z["row_split"] if bool(z["has_split"]) else None,
            cell_row=z["cell_row"], cell_col=z["cell_col"], cell_words=z["cell_words"],
            cell_chars=z["cell_chars"], cell_hash=z["cell_hash"], cell_turn_words=z["cell_turn_words"],
            cell_turn_chars=z["cell_turn_chars"], examples=meta["examples"],
            warnings=meta["warnings"],
        )


def build_file_index(path: Path, progress: Callable[[float], None] = lambda _: None) -> FileIndex:
    fmt = detect_format(path)
    if fmt is None:
        raise FormatError(f"Heimgeist cannot read {path.name}.")
    ix = _index_jsonl(path, progress)
    _save(ix, _index_path(path))
    return ix


# ==== several files: one dataset ==================================================================


@dataclass
class Dataset:
    """The records of all ticked files, numbered as one table: rows file after file, columns by first
    appearance. A column that has different types in different files counts as text."""

    columns: list[str]
    kinds: dict[str, str]
    n_rows: int
    row_split: np.ndarray | None  # int8 per row, or None if the data has no split
    cell_row: np.ndarray
    cell_col: np.ndarray
    cell_words: np.ndarray
    cell_chars: np.ndarray
    cell_hash: np.ndarray
    cell_turn_words: np.ndarray  # see FileIndex
    cell_turn_chars: np.ndarray
    examples: list[str | None]
    warnings: list[str]
    format: str
    reader: _Reader
    cache: dict[str, Any] = field(default_factory=dict)  # results computed from it, by settings
    question_col: int | None = None  # set on a view of question-and-answer pairs (see ``pairs``)
    messages_col: int | None = None  # set on a view of conversations with several turns (see ``conversations``)
    split_source: str | None = None  # where ``row_split`` comes from: "field" (a split field) or "file names"
    sources: list[tuple[str, int]] = field(default_factory=list)  # (file name, first row) of each file, in order

    def source_of(self, rows: np.ndarray) -> np.ndarray:
        """The index in ``sources`` of the file each row comes from (all 0 if the data has no files)."""
        if not self.sources:
            return np.zeros(len(rows), np.int64)
        starts = np.array([start for _, start in self.sources])
        return np.searchsorted(starts, rows, side="right") - 1

    @property
    def filled(self) -> np.ndarray:
        """Records per column."""
        return np.bincount(self.cell_col, minlength=len(self.columns))

    def texts(self, cells: np.ndarray) -> list[str]:
        """The texts of a few records (examples, previews), in the order asked for."""
        return self.reader.texts(self.cell_row[cells], self.cell_col[cells])

    def line(self, row: int) -> RawLine:
        """A row exactly as it stands in its file, for showing what is read from it."""
        return self.reader.line(row)

    def stream(self, cells: np.ndarray, every: int = 10_000,
               progress: Callable[[int], None] | None = None) -> Iterator[str]:
        """The texts of many records, read in file order: ``cells`` must be sorted by row."""
        for i, t in enumerate(self.reader.stream(self.cell_row[cells], self.cell_col[cells])):
            if progress and i % every == 0:
                progress(i)
            yield t


    def stream_pairs(self, cells: np.ndarray, every: int = 10_000,
                     progress: Callable[[int], None] | None = None) -> Iterator[tuple[str, str]]:
        """(question, answer) of many records of a pair view, read in file order."""
        assert isinstance(self.reader, _PairReader)
        for i, qa in enumerate(self.reader.pairs(self.cell_row[cells], self.cell_col[cells])):
            if progress and i % every == 0:
                progress(i)
            yield qa


    def stream_messages(self, cells: np.ndarray, every: int = 10_000,
                        progress: Callable[[int], None] | None = None) -> Iterator[list[dict[str, str]] | None]:
        """The turns of many records of a conversations view, read in file order; None for a value that is not
        a conversation with at least one answer."""
        assert isinstance(self.reader, _MessagesReader)
        for i, m in enumerate(self.reader.messages(self.cell_row[cells], self.cell_col[cells])):
            if progress and i % every == 0:
                progress(i)
            yield m


@dataclass
class RawLine:
    text: str  # the line as written in the file, without its line break
    file: str | None = None
    number: int | None = None  # line number in the file, counted from 1 (None where it is not known)


LINE_NUMBER_BYTES = 16 << 20  # line numbers are counted only this far into a file


class _Reader:
    def texts(self, rows: np.ndarray, cols: np.ndarray) -> list[str]:
        raise NotImplementedError

    def line(self, row: int) -> RawLine:
        raise NotImplementedError

    def stream(self, rows: np.ndarray, cols: np.ndarray) -> Iterator[str]:
        raise NotImplementedError


class _FileReader(_Reader):
    """Reads records back from their files by the row positions in the index."""

    def __init__(self, files: list[FileIndex], columns: list[str]) -> None:
        self.files = files
        self.starts = np.cumsum([0] + [f.n_rows for f in files])
        self.columns = columns  # texts are made with each file's own column types, as in its index

    def _row(self, f: io.BufferedReader, ix: FileIndex, local: int) -> dict[str, str]:
        f.seek(int(ix.row_offset[local]))
        obj = json.loads(f.readline())
        return {k: cell_text(v, ix.kinds.get(k, "text")) for k, v in obj.items() if k != "split"}

    def line(self, row: int) -> RawLine:
        fi = int(np.searchsorted(self.starts, row, side="right")) - 1
        ix = self.files[fi]
        offset = int(ix.row_offset[row - int(self.starts[fi])])
        with ix.path.open("rb") as f:
            number = f.read(offset).count(b"\n") + 1 if offset <= LINE_NUMBER_BYTES else None
            f.seek(offset)
            raw = f.readline()
        text = raw.decode("utf-8").removeprefix("\ufeff").rstrip("\r\n")
        return RawLine(text=text, file=ix.path.name, number=number)

    def texts(self, rows: np.ndarray, cols: np.ndarray) -> list[str]:
        out: list[str] = []
        handles: dict[int, io.BufferedReader] = {}
        try:
            for r, c in zip(rows.tolist(), cols.tolist(), strict=True):
                fi = int(np.searchsorted(self.starts, r, side="right")) - 1
                ix = self.files[fi]
                f = handles.get(fi) or handles.setdefault(fi, ix.path.open("rb"))
                out.append(self._row(f, ix, r - int(self.starts[fi])).get(self.columns[c], ""))
        finally:
            for f in handles.values():
                f.close()
        return out

    def stream(self, rows: np.ndarray, cols: np.ndarray) -> Iterator[str]:
        fi, f, ix = -1, None, None
        last_row, cached = -1, {}
        try:
            for r, c in zip(rows.tolist(), cols.tolist(), strict=True):
                if r != last_row:
                    i = int(np.searchsorted(self.starts, r, side="right")) - 1
                    if i != fi:
                        if f:
                            f.close()
                        fi, ix = i, self.files[i]
                        f = ix.path.open("rb")
                    assert f is not None and ix is not None
                    cached, last_row = self._row(f, ix, r - int(self.starts[fi])), r
                yield cached.get(self.columns[c], "")
        finally:
            if f:
                f.close()


class _TableReader(_Reader):
    def __init__(self, table: Table, columns: list[str]) -> None:
        self.table, self.columns = table, columns

    def _text(self, r: int, c: int) -> str:
        v = json_value(self.table.columns[self.columns[c]][r])
        if isinstance(v, float) and v.is_integer():
            v = int(v)
        return "" if v is None else str(v).strip()

    def texts(self, rows: np.ndarray, cols: np.ndarray) -> list[str]:
        return [self._text(r, c) for r, c in zip(rows.tolist(), cols.tolist(), strict=True)]

    def line(self, row: int) -> RawLine:
        """A table has no lines of its own: the row as the JSON Lines line that would hold it."""
        values = {c: self._text(row, i) for i, c in enumerate(self.columns)}
        return RawLine(text=json.dumps({k: v for k, v in values.items() if v}, ensure_ascii=False))

    def stream(self, rows: np.ndarray, cols: np.ndarray) -> Iterator[str]:
        for r, c in zip(rows.tolist(), cols.tolist(), strict=True):
            yield self._text(r, c)


class _PairReader(_Reader):
    """Reads a question and its answer from the same row; as one text they are joined by a line break."""

    def __init__(self, base: _Reader, question_col: int) -> None:
        self.base, self.question_col = base, question_col

    def line(self, row: int) -> RawLine:
        return self.base.line(row)

    def pairs(self, rows: np.ndarray, cols: np.ndarray) -> Iterator[tuple[str, str]]:
        both = np.empty(2 * len(rows), dtype=np.int64)
        both[0::2] = both[1::2] = rows
        which = np.empty(2 * len(cols), dtype=np.int64)
        which[0::2], which[1::2] = self.question_col, cols
        texts = self.base.stream(both, which)  # a row's values are read once: both come from the same row
        for q in texts:
            yield q, next(texts)

    def texts(self, rows: np.ndarray, cols: np.ndarray) -> list[str]:
        qs = self.base.texts(rows, np.full(len(rows), self.question_col))
        return [f"{q}\n{a}" for q, a in zip(qs, self.base.texts(rows, cols), strict=True)]

    def stream(self, rows: np.ndarray, cols: np.ndarray) -> Iterator[str]:
        for q, a in self.pairs(rows, cols):
            yield f"{q}\n{a}"


class _MessagesReader(_Reader):
    """Reads a list of messages (stored as JSON text) as a conversation; as one text, its turns are joined by
    line breaks. A value that is not a conversation gives no text."""

    def __init__(self, base: _Reader) -> None:
        self.base = base

    def line(self, row: int) -> RawLine:
        return self.base.line(row)

    def messages(self, rows: np.ndarray, cols: np.ndarray) -> Iterator[list[dict[str, str]] | None]:
        for raw in self.base.stream(rows, cols):
            yield normalize_messages(raw)

    @staticmethod
    def _text(m: list[dict[str, str]] | None) -> str:
        return messages_text(m) if m else ""

    def texts(self, rows: np.ndarray, cols: np.ndarray) -> list[str]:
        return [self._text(normalize_messages(t)) for t in self.base.texts(rows, cols)]

    def stream(self, rows: np.ndarray, cols: np.ndarray) -> Iterator[str]:
        for m in self.messages(rows, cols):
            yield self._text(m)


def conversations(data: Dataset, column: str) -> Dataset:
    """A view of ``data`` with one record per value of ``column``, read as a conversation with several turns.
    Words and characters are those of the turns' contents, not of the JSON the list is written in. Its
    fingerprint is that of the list as JSON: two records are the same only if all their messages are."""
    c = data.columns.index(column)
    cells = np.flatnonzero(data.cell_col == c)
    words, chars = data.cell_turn_words[cells], data.cell_turn_chars[cells]
    return Dataset(
        columns=data.columns, kinds=data.kinds, n_rows=data.n_rows, row_split=data.row_split,
        cell_row=data.cell_row[cells], cell_col=data.cell_col[cells], cell_words=words, cell_chars=chars,
        cell_hash=data.cell_hash[cells], cell_turn_words=words, cell_turn_chars=chars, examples=data.examples,
        warnings=[],
        format=data.format, reader=_MessagesReader(data.reader), messages_col=c, split_source=data.split_source,
        sources=data.sources,
    )


def pairs(data: Dataset, question: str, answer: str) -> Dataset:
    """A view of ``data`` with one record per row that has both a question and an answer.

    Each record stands at the row's answer: its words and characters are those of question and answer together,
    and its fingerprint mixes both, so two records are the same only if question and answer both are.
    """
    q, a = data.columns.index(question), data.columns.index(answer)
    qc, ac = np.flatnonzero(data.cell_col == q), np.flatnonzero(data.cell_col == a)
    _, qi, ai = np.intersect1d(data.cell_row[qc], data.cell_row[ac], assume_unique=True, return_indices=True)
    qc, ac = qc[qi], ac[ai]  # sorted by row
    mixed = (data.cell_hash[qc] * np.uint64(0x9E3779B97F4A7C15)) ^ data.cell_hash[ac]  # wraps around, as meant
    return Dataset(
        columns=data.columns, kinds=data.kinds, n_rows=data.n_rows, row_split=data.row_split,
        cell_row=data.cell_row[ac], cell_col=data.cell_col[ac],
        cell_words=data.cell_words[qc] + data.cell_words[ac],
        cell_chars=data.cell_chars[qc] + data.cell_chars[ac] + 1,
        cell_turn_words=data.cell_words[qc] + data.cell_words[ac],
        cell_turn_chars=data.cell_chars[qc] + data.cell_chars[ac] + 1,
        cell_hash=mixed, examples=data.examples, warnings=[], format=data.format,
        reader=_PairReader(data.reader, q), question_col=q, split_source=data.split_source, sources=data.sources,
    )


def combine(files: list[FileIndex]) -> Dataset:
    """One dataset from several files: their lines one after another, fields by first appearance. If every
    file's name names a split (``split_from_filename``) and no file has a "split" field, the names decide."""
    columns: list[str] = []
    for f in files:
        columns += [c for c in f.columns if c not in columns]
    kinds: dict[str, str] = {}
    for c in columns:
        ks = {f.kinds[c] for f in files if c in f.kinds and c in f.columns}
        kinds[c] = ks.pop() if len(ks) == 1 else "text"
    order = {c: i for i, c in enumerate(columns)}
    rows, cols, base = [], [], 0
    for f in files:
        remap = np.array([order[c] for c in f.columns], dtype=np.int16)
        rows.append(f.cell_row + base)
        cols.append(remap[f.cell_col] if len(f.cell_col) else f.cell_col.astype(np.int16))
        base += f.n_rows
    n_rows = base

    row_split, split_source = None, None
    if any(f.row_split is not None for f in files):
        split_source = "field"
        row_split = np.concatenate([f.row_split if f.row_split is not None
                                    else np.full(f.n_rows, SPLIT_UNKNOWN, np.int8) for f in files])
        kinds["split"] = "text"
    elif len(files) > 1:
        names = [split_from_filename(f.path) for f in files]
        if all(names):
            split_source = "file names"
            row_split = np.concatenate([np.full(f.n_rows, SPLIT_CODES[n], np.int8)  # type: ignore[index]
                                        for f, n in zip(files, names, strict=True)])
            kinds["split"] = "text"

    examples: list[str | None] = []
    for c in columns:
        examples.append(next((f.examples[f.columns.index(c)] for f in files
                              if c in f.columns and f.examples[f.columns.index(c)]), None))
    formats = {f.format for f in files}
    cat = np.concatenate
    return Dataset(
        columns=columns, kinds=kinds, n_rows=n_rows, row_split=row_split,
        cell_row=cat(rows) if rows else np.zeros(0, np.int64),
        cell_col=cat(cols) if cols else np.zeros(0, np.int16),
        cell_words=cat([f.cell_words for f in files]), cell_chars=cat([f.cell_chars for f in files]),
        cell_hash=cat([f.cell_hash for f in files]), cell_turn_words=cat([f.cell_turn_words for f in files]),
        cell_turn_chars=cat([f.cell_turn_chars for f in files]), examples=examples,
        warnings=[w for f in files for w in f.warnings],
        format=formats.pop(),
        reader=_FileReader(files, columns), split_source=split_source,
        sources=[(f.path.name, int(start)) for f, start in zip(files, np.cumsum([0] + [f.n_rows for f in files]),
                                                                 strict=False)],
    )


def from_table(table: Table) -> Dataset:
    """A dataset from a table already in memory (the example datasets): no files to read back."""
    columns = [c for c in table.columns if c != "split"]
    reader = _TableReader(table, columns)
    cells = _Cells()
    for ci, c in enumerate(columns):
        for r in range(table.n_rows):
            text = reader._text(r, ci)
            if text:
                cells.add(r, c, text)
    a = cells.arrays()
    order = {c: i for i, c in enumerate(columns)}
    to_columns = np.array([order[n] for n in a["names"]], dtype=np.int16)
    sort = np.lexsort((a["col"], a["row"]))  # rows first, as files are read
    row_split = None
    if "split" in table.columns:
        row_split = np.array([_split_code(v) for v in table.columns["split"]], dtype=np.int8)
    col = to_columns[a["col"]] if len(a["col"]) else a["col"]
    return Dataset(
        columns=columns, kinds=dict(table.kinds), n_rows=table.n_rows, row_split=row_split,
        cell_row=a["row"][sort], cell_col=col[sort], cell_words=a["words"][sort], cell_chars=a["chars"][sort],
        cell_hash=a["hash"][sort], cell_turn_words=a["turn_words"][sort], cell_turn_chars=a["turn_chars"][sort],
        examples=[a["examples"].get(c) for c in columns], warnings=list(table.warnings),
        format=table.format, reader=reader, split_source="field" if row_split is not None else None,
    )


# ==== building in the background ====================================================================


@dataclass
class Reading:
    """A file being indexed: shown on the page while the user waits."""

    message: str
    progress: float | None


class _Builds:
    """Indexes in memory and the ones being built. One background thread per file; a request waits briefly,
    so that small files appear at once."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.ready: dict[str, FileIndex] = {}  # by index path
        self.failed: dict[str, str] = {}
        self.running: dict[str, tuple[threading.Event, list[float]]] = {}

    def _start(self, path: Path, key: str) -> tuple[threading.Event, list[float]]:
        done, fraction = threading.Event(), [0.0]
        self.running[key] = (done, fraction)

        def work() -> None:
            try:
                saved = Path(key)
                if saved.is_file():
                    ix = _load(path, saved)
                else:
                    ix = build_file_index(path, lambda x: fraction.__setitem__(0, x))
                with self.lock:
                    self.ready[key] = ix
                    while len(self.ready) > 16:
                        self.ready.pop(next(iter(self.ready)))
            except FormatError as exc:
                with self.lock:
                    self.failed[key] = str(exc)
            except Exception as exc:  # reported to the user, not swallowed
                with self.lock:
                    self.failed[key] = f"{path.name} could not be read: {exc}"
            finally:
                with self.lock:
                    self.running.pop(key, None)
                done.set()

        threading.Thread(target=work, name=f"index-{path.name}", daemon=True).start()
        return done, fraction

    def get(self, paths: list[Path], wait: float | None = None,
            progress: Callable[[float, str], None] | None = None) -> tuple[list[FileIndex] | None, Reading | None]:
        """The indexes of ``paths``, or what is still being read. With ``progress`` it blocks until all are
        ready. Raises FormatError for a file that cannot be read."""
        keys = [str(_index_path(p)) for p in paths]
        wait = WAIT_SECONDS if wait is None else wait
        with self.lock:
            waits = []
            for p, k in zip(paths, keys, strict=True):
                if k in self.failed:
                    raise FormatError(self.failed[k])
                if k not in self.ready:
                    waits.append((p, self.running.get(k) or self._start(p, k)))
        total = sum(p.stat().st_size for p in paths) or 1
        if progress:
            for p, (done, _) in waits:
                while not done.wait(0.25):
                    progress(sum(q.stat().st_size * f[0] for q, (_, f) in waits) / total, f"Reading {p.name}…")
        else:
            for _, (done, _) in waits:
                done.wait(max(0.0, wait))
                wait = 0.0  # one wait for all files together
        with self.lock:
            for k in keys:
                if k in self.failed:
                    raise FormatError(self.failed[k])
            missing = [(p, self.running.get(k)) for p, k in zip(paths, keys, strict=True) if k not in self.ready]
            if missing:
                p, run = missing[0]
                share = sum(q.stat().st_size * (r[1][0] if r else 0.0) for q, r in missing)
                left = sum(q.stat().st_size for q, _ in missing)
                return None, Reading(message=f"Reading {p.name}…", progress=share / left if left else None)
            return [self.ready[k] for k in keys], None


BUILDS = _Builds()
