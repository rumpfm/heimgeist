"""A prepared split as tokens, encoded once and kept on disk.

Training reads its windows straight from this file, so the text never has to fit in memory: three billion tokens
take 6 GB on disk and almost nothing in memory. The file is the same token stream training used to build in
memory: each record's tokens followed by an end-of-text token.

The encoding is kept in the project's outputs (``.tokens/``), named after the split and checked against the
split file and the tokenizer: any change to either encodes again. Large splits are encoded by several processes.
Next to the tokens the encoding notes what the tokenizer step reports: tokens per record, how often each token
occurs, and how many are unknown.

A split with question-and-answer records also gets a mask: one byte per token, 1 where the model learns to predict
the token and 0 where it only reads it (see core/conversation.py). Splits of plain text have no mask: every token
counts.
"""

from __future__ import annotations

import array
import hashlib
import json
import math
import os
import sys
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from heimgeist.core.conversation import encode_record, is_conversation
from heimgeist.core.tokenizers.model import EOS, Tokenizer

TOKENS_DIR = ".tokens"
CHUNK_BYTES = 32 << 20  # a split is cut into parts of this size, one process each
PARALLEL_FROM = 64 << 20  # smaller splits are encoded in one go


@dataclass
class TokenFile:
    ids: np.ndarray  # read-only, from disk: uint16 if the vocabulary fits, else uint32
    lengths: np.ndarray  # int32: tokens per record, without its end-of-text token
    usage: np.ndarray  # int64 per token id: how often it occurs (end-of-text tokens not counted)
    unk: int  # unknown tokens
    chars: int  # characters of all texts
    mask: np.ndarray | None = None  # uint8 per token, from disk: 1 if it is learned; None if every token is

    @property
    def records(self) -> int:
        return len(self.lengths)


def _dtype(vocab_size: int) -> type:
    return np.uint16 if vocab_size <= 65_536 else np.uint32


def record_tokens(tok: Tokenizer, record: dict, field: str = "text") -> tuple[list[int], list[int]]:
    """A record as it is stored for training: its tokens and the end-of-text after them, with the mask."""
    ids, learn = encode_record(tok, record, field)
    # a conversation ends at its <|end|>, not at the end-of-text
    return [*ids, tok.ids[EOS]], [*learn, 0 if is_conversation(record) else 1]


def _encode_part(split: str, tokenizer: str, field: str, start: int, end: int, out: str) -> dict:
    """Encode the records whose line starts in [start, end) and write their tokens to ``out``, and their mask to
    ``out``.mask if any record is a conversation. Runs in a worker process for large splits."""
    tok = Tokenizer.load(Path(tokenizer))
    eos, unk_id = tok.ids[EOS], tok.unk_id
    buf = array.array("I")
    mask = array.array("B")
    lengths = array.array("i")
    chars = 0
    masked = False
    with open(split, "rb") as f:
        if start:
            f.seek(start - 1)
            f.readline()  # the rest of the line that began before this part
        pos = f.tell()
        while pos < end:
            line = f.readline()
            if not line:
                break
            pos += len(line)
            if not line.strip():
                continue
            record = json.loads(line)
            ids, learn = record_tokens(tok, record, field)
            masked = masked or is_conversation(record)
            buf.extend(ids)
            mask.extend(learn)
            lengths.append(len(ids) - 1)
            chars += len(record[field])
    ids_np = np.frombuffer(buf, dtype=np.uint32)
    ids_np.astype(_dtype(tok.size)).tofile(out)
    if masked:
        np.frombuffer(mask, dtype=np.uint8).tofile(out + ".mask")
    content = ids_np[ids_np != eos] if len(ids_np) else ids_np
    return {
        "lengths": np.frombuffer(lengths, dtype=np.int32).copy(),
        "usage": np.bincount(content, minlength=tok.size).astype(np.int64),
        "unk": int((content == unk_id).sum()),
        "chars": chars,
        "masked": masked,
        "tokens": len(ids_np),
    }


def _parts(size: int) -> list[tuple[int, int]]:
    n = max(1, math.ceil(size / CHUNK_BYTES))
    bounds = [round(i * size / n) for i in range(n + 1)]
    return list(zip(bounds, bounds[1:], strict=False))


def _workers() -> int:
    if getattr(sys, "frozen", False):  # a packaged app cannot start Python worker processes the usual way
        return 1
    return max(1, (os.cpu_count() or 2) - 1)


def _key(split: Path, tokenizer: Path, field: str) -> str:
    st = split.stat()
    h = hashlib.sha256(tokenizer.read_bytes())
    h.update(f"{split.resolve()}|{st.st_size}|{st.st_mtime_ns}|{field}".encode())
    return h.hexdigest()[:16]


def _name(split: Path, root: Path) -> str:
    """A readable name per split file: the folders below the outputs folder and the file name."""
    try:
        rel = split.resolve().relative_to(root.parent.resolve())
    except ValueError:
        rel = Path(split.name)
    return "-".join([*rel.parts[:-1], rel.stem])


def encoded(split: Path, tokenizer: Path, root: Path, field: str = "text",
            progress: Callable[[float], None] = lambda _: None) -> TokenFile:
    """The split as tokens, from ``root`` (the project's ``.tokens`` folder) if it was encoded before with this
    tokenizer, else encoded now. Earlier encodings of the same split are removed."""
    root.mkdir(parents=True, exist_ok=True)
    name, key = _name(split, root), _key(split, tokenizer, field)
    bin_path, meta_path = root / f"{name}.{key}.bin", root / f"{name}.{key}.npz"
    mask_path = root / f"{name}.{key}.mask"
    if not (bin_path.is_file() and meta_path.is_file()):
        _encode(split, tokenizer, field, bin_path, meta_path, mask_path, progress)
        for old in root.glob(f"{name}.*"):
            if old not in (bin_path, meta_path, mask_path):
                old.unlink(missing_ok=True)
    return _load(bin_path, meta_path, mask_path)


def cached(split: Path, tokenizer: Path, root: Path, field: str = "text") -> TokenFile | None:
    """The split as tokens if it was encoded before with this tokenizer; never encodes."""
    if not (split.is_file() and tokenizer.is_file()):
        return None
    name, key = _name(split, root), _key(split, tokenizer, field)
    bin_path, meta_path = root / f"{name}.{key}.bin", root / f"{name}.{key}.npz"
    if not (bin_path.is_file() and meta_path.is_file()):
        return None
    return _load(bin_path, meta_path, root / f"{name}.{key}.mask")


def paths(split: Path, tokenizer: Path, root: Path, field: str = "text") -> tuple[Path, Path, Path]:
    """The files an encoding of the split is kept in: tokens, description (lengths, counts) and mask. The mask
    file exists only for conversations."""
    name, key = _name(split, root), _key(split, tokenizer, field)
    return root / f"{name}.{key}.bin", root / f"{name}.{key}.npz", root / f"{name}.{key}.mask"


def open_encoded(bin_path: Path) -> TokenFile:
    """An encoding from its token file, with the description and mask next to it (as ``paths`` names them)."""
    return _load(bin_path, bin_path.with_suffix(".npz"), bin_path.with_suffix(".mask"))


def _load(bin_path: Path, meta_path: Path, mask_path: Path) -> TokenFile:
    with np.load(meta_path) as z:
        dtype = np.dtype(str(z["dtype"]))
        lengths, usage, unk, chars = z["lengths"], z["usage"], int(z["unk"]), int(z["chars"])
    ids = np.memmap(bin_path, dtype=dtype, mode="r") if bin_path.stat().st_size else np.zeros(0, dtype)
    mask = np.memmap(mask_path, dtype=np.uint8, mode="r") if mask_path.is_file() and len(ids) else None
    return TokenFile(ids=ids, lengths=lengths, usage=usage, unk=unk, chars=chars, mask=mask)


def _encode(split: Path, tokenizer: Path, field: str, bin_path: Path, meta_path: Path, mask_path: Path,
            progress: Callable[[float], None]) -> None:
    size = split.stat().st_size
    parts = _parts(size)
    outs = [bin_path.with_name(f"{bin_path.name}.{i}.part") for i in range(len(parts))]
    results: list[dict | None] = [None] * len(parts)
    workers = min(_workers(), len(parts)) if size >= PARALLEL_FROM else 1
    done = 0
    try:
        if workers > 1:
            import multiprocessing as mp

            with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
                futures = {pool.submit(_encode_part, str(split), str(tokenizer), field, a, b, str(o)): i
                           for i, ((a, b), o) in enumerate(zip(parts, outs, strict=True))}
                try:
                    for fut in as_completed(futures):
                        i = futures[fut]
                        results[i] = fut.result()
                        done += parts[i][1] - parts[i][0]
                        progress(done / max(1, size))
                except BaseException:
                    pool.shutdown(cancel_futures=True)
                    raise
        for i, ((a, b), o) in enumerate(zip(parts, outs, strict=True)):
            if results[i] is None:
                results[i] = _encode_part(str(split), str(tokenizer), field, a, b, str(o))
                done += b - a
                progress(done / max(1, size))
        # One file, parts in order: the same stream as encoding the records one after another.
        tmp = bin_path.with_name(bin_path.name + ".part")
        with tmp.open("wb") as f:
            for o in outs:
                with o.open("rb") as part:
                    while block := part.read(64 << 20):
                        f.write(block)
        res = [r for r in results if r is not None]
        mask_tmp = mask_path.with_name(mask_path.name + ".part")
        mask_path.unlink(missing_ok=True)
        if any(r["masked"] for r in res):  # parts of plain text count every token
            with mask_tmp.open("wb") as f:
                for o, r in zip(outs, res, strict=True):
                    m = Path(f"{o}.mask")
                    f.write(m.read_bytes() if m.is_file() else np.ones(r["tokens"], np.uint8).tobytes())
        vocab = len(res[0]["usage"]) if res else 0
        meta_tmp = meta_path.with_name(meta_path.name + ".part")
        with meta_tmp.open("wb") as f:
            np.savez(
                f, dtype=np.array(np.dtype(_dtype(vocab)).name),
                lengths=np.concatenate([r["lengths"] for r in res]) if res else np.zeros(0, np.int32),
                usage=np.sum([r["usage"] for r in res], axis=0) if res else np.zeros(0, np.int64),
                unk=np.array(sum(r["unk"] for r in res)), chars=np.array(sum(r["chars"] for r in res)),
            )
        if mask_tmp.is_file():
            mask_tmp.replace(mask_path)
        tmp.replace(bin_path)
        meta_tmp.replace(meta_path)
    finally:
        for o in outs:
            o.unlink(missing_ok=True)
            Path(f"{o}.mask").unlink(missing_ok=True)
