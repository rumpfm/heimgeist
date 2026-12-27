"""The files a run produced, and what is inside them.

The file explorer lists a run's ``artifacts/`` (the output of each step) and ``versions/`` (saved checkpoints);
hidden folders (caches such as ``.tokens``), files being written, Heimgeist's own bookkeeping
(``about_files.internal``) and each checkpoint's copy of the tokenizer are left out. ``inspect`` reads one file
and returns its real structure, by type:

- ``.pt``: every tensor with its name, role, shape, data type and size; on request a window of one tensor's
  values that can be moved over every dimension, its dimensions named (token, embedding dimension, …) and its
  entries labelled (tokens, head·feature);
- a tokenizer (``heimgeist-tokenizer`` JSON): its vocabulary with each token's bytes, by part (special, base, merges);
- other JSON: the parsed document, long lists and strings shortened;
- ``.jsonl``: the raw lines, page by page;
- ``.npz`` / ``.npy``: arrays with shape, type and first values; anything else: text or the first bytes in hex.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from heimgeist.core import versions
from heimgeist.core.about_files import about, internal, tensor_role
from heimgeist.core.tokenizers.model import CHAR_TO_BYTE, vocab_parts
from heimgeist.core.tokenizers.text import SPACE, show_token

ROOTS = ("artifacts", "versions")
# Not a file: a step's results, shown as a page among the files it produced, once its summary file exists.
SUMMARY = "summary"
SUMMARY_WHAT = {
    "data": "The prepared dataset at a glance: records per split, what the cleaning removed, the mixture of your "
    "files, lengths, words and characters, and every record to browse.",
    "architecture": "The built model at a glance: its size, its parts and their parameters, how it was designed, "
    "one batch of text flowing through it and what it writes before training.",
    "tokenizer": "The trained tokenizer at a glance: its vocabulary, how many tokens a text becomes, how it "
    "compares with characters and words, and how it splits your own text.",
}
PAGE = 100  # vocabulary entries, merges or lines per page
JSON_ITEMS = 40  # items of a list shown before "… n more"
JSON_KEYS = 150
JSON_STRING = 400
EXACT_LINES_BYTES = 64 << 20  # files up to this size have their lines counted, larger ones estimated
LINE_CHARS = 4000
TENSOR_ROWS, TENSOR_COLS = 20, 14  # the window of a tensor's values
WRAP = 16  # a vector is shown in rows of this many values
HIST_SAMPLE = 1_000_000


class NotInspectable(ValueError):
    pass


def _hidden(part: str) -> bool:
    return part.startswith(".") or part.endswith(".part")


# A checkpoint's files that its info page shows instead (versions/<n>/info): its training record, and the
# look inside that earlier versions of Heimgeist computed.
VERSION_SHOWN_AS_INFO = {"training.json", "inside.json"}
INFO = "info"  # not a file: a checkpoint's info page, among its files
INFO_WHAT = ("What this checkpoint is: where in its training run it was saved, its model, settings and data, "
             "and the loss of the run with its step marked.")


def _shown_elsewhere(parts: tuple[str, ...]) -> bool:
    """A checkpoint's copy of the tokenizer (kept so the checkpoint loads on its own, but not listed, since a
    project has one tokenizer, fixed with its model, and the Tokenizer step's output shows it), the test-set
    answers earlier versions of Heimgeist kept with it, and the files its info page shows instead."""
    if len(parts) > 3 and parts[0] == "versions" and parts[2] in (versions.TOKENIZER_DIR, "tests"):
        return True  # its tokenizer, and the test-set answers earlier versions of Heimgeist scored
    return len(parts) == 3 and parts[0] == "versions" and parts[2] in VERSION_SHOWN_AS_INFO


def list_files(run_dir: Path, summaries: Sequence[Any] = ()) -> list[dict[str, Any]]:
    """Every file under artifacts/ and versions/ worth looking at, as {path, size, mtime, what}, by path (files of
    the checkpoint that is the current model with ``current``); and the
    summary page of each step in ``summaries`` (steps with ``id`` and ``title``) that has produced results."""
    out = []
    current = versions.current_id(run_dir)
    for root in ROOTS:
        base = run_dir / root
        if not base.is_dir():
            continue
        for f in base.rglob("*"):
            rel = f.relative_to(run_dir)
            if f.is_file() and not any(_hidden(p) for p in rel.parts) and not internal(rel.parts) \
                    and not _shown_elsewhere(rel.parts):
                st = f.stat()
                entry = {"path": rel.as_posix(), "size": st.st_size, "mtime": st.st_mtime,
                         "what": about(rel.parts)["what"]}
                if current is not None and rel.parts[:2] == ("versions", current):
                    entry["current"] = True  # this checkpoint is the run's current model
                out.append(entry)
    vroot = run_dir / versions.VERSIONS_DIR
    for d in sorted(vroot.iterdir()) if vroot.is_dir() else []:
        if (d / versions.INFO).is_file():
            st = (d / versions.INFO).stat()
            out.append({"path": f"versions/{d.name}/{INFO}", "size": st.st_size, "mtime": st.st_mtime,
                        "view": "checkpoint", "what": INFO_WHAT})
    for step in summaries:
        stats = run_dir / "artifacts" / step.id / getattr(step, "summary_file", "stats.json")
        if stats.is_file():
            st = stats.stat()
            out.append({"path": f"artifacts/{step.id}/{SUMMARY}", "size": st.st_size, "mtime": st.st_mtime,
                        "view": "summary", "step": step.id,
                        "what": SUMMARY_WHAT.get(step.id, f"What the {step.title} step produced, at a glance.")})
    return sorted(out, key=lambda e: e["path"])


def resolve(run_dir: Path, rel: str, folders: bool = False) -> Path:
    """The file at ``rel`` in the run, if it is one the explorer shows (with ``folders``, or a folder of them)."""
    parts = Path(rel).parts
    if not parts or parts[0] not in ROOTS or any(p in ("..", "") or _hidden(p) for p in parts) or internal(parts):
        raise NotInspectable("Not a file of this run.")
    f = (run_dir / rel).resolve()
    if not f.is_relative_to(run_dir.resolve()) or not (f.is_file() or (folders and f.is_dir())):
        raise NotInspectable("Not a file of this run.")
    return f


def _origin(parts: tuple[str, ...]) -> str:
    if parts[0] == "versions" and len(parts) > 1:
        return f"Saved checkpoint v{int(parts[1])}" if parts[1].isdigit() else "Saved checkpoint"
    return f"Output of the {parts[1]} step" if len(parts) > 2 else "Run record"


def inspect(run_dir: Path, rel: str, params: dict[str, str]) -> dict[str, Any]:
    f = resolve(run_dir, rel)
    st = f.stat()
    head = {"path": rel, "absolute": str(f), "name": f.name, "size": st.st_size,
            "modified": datetime.fromtimestamp(st.st_mtime, UTC).isoformat(), "origin": _origin(Path(rel).parts)}
    suffix = f.suffix.lower()
    if suffix in (".pt", ".pth"):
        body = _tensors(f, run_dir, rel, params)
    elif suffix == ".json":
        body = _json(f, params)
    elif suffix == ".jsonl":
        body = _jsonl(f, params)
    elif suffix in (".npz", ".npy"):
        body = _arrays(f)
    else:
        body = _raw(f)
    return {**head, **body, "about": about(Path(rel).parts, body.get("kind"))}


# ==== tensors =======================================================================================


@lru_cache(maxsize=4)
def _load(path: str, mtime: float) -> dict[str, Any]:
    import torch

    obj = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    flat: dict[str, Any] = {}

    def walk(prefix: str, v: Any) -> None:
        if isinstance(v, dict):
            for k, x in v.items():
                walk(f"{prefix}.{k}" if prefix else str(k), x)
        elif isinstance(v, list | tuple) and v and not all(isinstance(x, int | float | str | bool) for x in v):
            for i, x in enumerate(v):
                walk(f"{prefix}.{i}" if prefix else str(i), x)
        else:
            flat[prefix or "value"] = v

    walk("", obj)
    return flat


@lru_cache(maxsize=8)
def _read_json(path: str, mtime: float) -> Any:
    return json.loads(Path(path).read_text())


def _json_file(f: Path) -> Any:
    return _read_json(str(f), f.stat().st_mtime) if f.is_file() else None


def _own_version(run_dir: Path, rel: str) -> Path | None:
    """The checkpoint folder a weights file belongs to: its own for a file under versions/, the one the
    current model is for the trained model under artifacts/training (the run's settings may have changed
    since: the checkpoint keeps the config and tokenizer it was trained with)."""
    parts = Path(rel).parts
    if parts[0] == "versions" and len(parts) > 2:
        return run_dir / "versions" / parts[1]
    if parts[:2] == ("artifacts", "training"):
        vid = versions.current_id(run_dir)
        return run_dir / "versions" / vid if vid else None
    return None


def _vocab_near(run_dir: Path, rel: str) -> list[str] | None:
    """The vocabulary of the tokenizer that goes with a weights file: its checkpoint's own, else the run's."""
    own = _own_version(run_dir, rel)
    candidates = [own / "tokenizer"] if own else []
    candidates += [run_dir / "artifacts" / "base", run_dir / "artifacts" / "tokenizer"]
    for d in candidates:
        try:
            manifest = _json_file(d / "tokenizer.json")
            if not manifest:
                continue
            files = [t["file"] for t in manifest["tokenizers"].values()]
            data = _json_file(d / files[0])
            return _vocab_texts(str(d / files[0]), (d / files[0]).stat().st_mtime, data.get("algorithm"))
        except (OSError, ValueError, KeyError, IndexError, AttributeError):
            continue
    return None


@lru_cache(maxsize=4)
def _vocab_texts(path: str, mtime: float, algorithm: str | None) -> list[str]:
    return [_token_text(t, algorithm) for t in _read_json(path, mtime)["vocab"]]


def _config_near(run_dir: Path, rel: str) -> dict[str, Any]:
    """The architecture that goes with a weights file (vocabulary size, heads, tied embeddings, …)."""
    own = _own_version(run_dir, rel)
    candidates = [own / "training.json"] if own else []
    if Path(rel).parts[:2] == ("artifacts", "training"):  # its own record before the run's current design
        candidates.append(run_dir / "artifacts" / "training" / "training.json")
    candidates += [run_dir / "artifacts" / "architecture" / "model.json", run_dir / "artifacts" / "training" /
                   "training.json", run_dir / "artifacts" / "base" / "base.json"]
    for f in candidates:
        try:
            d = _json_file(f) or {}
        except (OSError, ValueError):
            continue
        cfg = d.get("model_config") or d.get("config")
        if isinstance(cfg, dict) and "d_model" in cfg:
            return cfg
    return {}


def _tensors(f: Path, run_dir: Path, rel: str, params: dict[str, str]) -> dict[str, Any]:
    import torch

    try:
        flat = _load(str(f), f.stat().st_mtime)
    except Exception as e:  # noqa: BLE001 - not a weights file torch can read safely
        return {"kind": "binary", **_raw(f), "note": f"Not readable as tensors: {e}"}
    cfg = _config_near(run_dir, rel)
    rows, other, total, nbytes = [], [], 0, 0
    for name, v in flat.items():
        if isinstance(v, torch.Tensor):
            shape = list(v.shape)
            rows.append({"name": name, "role": tensor_role(name, shape, cfg)["role"], "shape": shape,
                         "dtype": str(v.dtype).removeprefix("torch."), "numel": v.numel(),
                         "bytes": v.numel() * v.element_size()})
            total += v.numel()
            nbytes += v.numel() * v.element_size()
        else:
            other.append({"name": name, "value": _shrink(v)})
    out: dict[str, Any] = {"kind": "tensors", "tensors": rows, "values": other, "total": total, "bytes": nbytes}
    name = params.get("tensor")
    if name and isinstance(flat.get(name), torch.Tensor):
        out["tensor"] = _tensor_view(f, name, flat[name], run_dir, rel, cfg, params)
    return out


@lru_cache(maxsize=16)
def _summary(path: str, mtime: float, name: str) -> dict[str, Any]:
    import torch

    t = _load(path, mtime)[name]
    flat = t.detach().reshape(-1).to(torch.float32)
    sample = flat if flat.numel() <= HIST_SAMPLE else flat[torch.linspace(0, flat.numel() - 1, HIST_SAMPLE).long()]
    lo, hi = float(sample.min()), float(sample.max())
    counts = torch.histc(sample, bins=40, min=lo, max=hi if hi > lo else lo + 1).tolist()
    return {
        "stats": {"mean": float(sample.mean()), "std": float(sample.std()) if sample.numel() > 1 else 0.0,
                  "min": lo, "max": hi, "abs_mean": float(sample.abs().mean())},
        "histogram": {"min": lo, "max": hi if hi > lo else lo + 1, "counts": [int(c) for c in counts],
                      "counted": sample.numel(), "of": flat.numel()},
    }


def _int(v: str | None, default: int = 0) -> int:
    try:
        return int(v) if v not in (None, "") else default
    except ValueError:
        return default


def _labels(kind: str | None, start: int, count: int, vocab: list[str] | None, cfg: dict[str, Any]) -> list[str] | None:
    """Names for the entries start … start+count-1 of a dimension: tokens, or head·feature."""
    if kind == "token" and vocab:
        return vocab[start:start + count]
    heads, d = cfg.get("n_heads"), cfg.get("d_model")
    if kind == "head" and heads and d and d % heads == 0:
        hd = d // heads
        return [f"h{i // hd}·{i % hd}" for i in range(start, start + count)]
    return None


def _tensor_view(f: Path, name: str, t: Any, run_dir: Path, rel: str, cfg: dict[str, Any],
                 params: dict[str, str]) -> dict[str, Any]:
    """One tensor: its role, named dimensions, statistics and a window of its values.

    A matrix is shown as it is (rows: first dimension, columns: second); a tensor of more dimensions as the
    matrix of its last two at the indices ``at`` of the others; a vector wrapped in rows of WRAP values. The
    window starts at ``row`` and ``col``; ``find`` jumps to the row of a token."""
    import torch

    shape = list(t.shape)
    role = tensor_role(name, shape, cfg)
    dims = [{**d, "size": s} for d, s in zip(role["dims"], shape, strict=False)]
    view: dict[str, Any] = {"name": name, "shape": shape, "dtype": str(t.dtype).removeprefix("torch."),
                            "role": role["role"], "what": role["what"], "dims": dims,
                            **_summary(str(f), f.stat().st_mtime, name)}
    if t.dim() == 0:
        view["scalar"] = float(t)
        return view
    at: list[int] = []
    if t.dim() == 1:
        n = shape[0]
        m = torch.nn.functional.pad(t.detach().to(torch.float32), (0, -n % WRAP)).reshape(-1, WRAP)
        row_dim, col_dim = None, None
    else:
        given = [_int(x) for x in params.get("at", "").split(",")] if params.get("at") else []
        at = [max(0, min(given[i] if i < len(given) else 0, s - 1)) for i, s in enumerate(shape[:-2])]
        m = t[tuple(at)].detach() if at else t.detach()
        row_dim, col_dim = dims[-2], dims[-1]
    rows_total, cols_total = m.shape
    vocab = _vocab_near(run_dir, rel) if row_dim and row_dim["labels"] == "token" else None
    if vocab is not None and len(vocab) != rows_total:
        vocab = None
    row = _int(params.get("row"))
    find = params.get("find", "")
    if find and vocab:
        hit = next((i for i, v in enumerate(vocab) if v == find), None)
        if hit is None:
            hit = next((i for i, v in enumerate(vocab) if find in v), None)
        view["found"] = hit
        row = hit if hit is not None else row
    row = max(0, min(row, rows_total - 1))
    col = max(0, min(_int(params.get("col")), cols_total - 1))
    window = m[row:row + TENSOR_ROWS, col:col + (WRAP if t.dim() == 1 else TENSOR_COLS)].to(torch.float32)
    values = [[round(float(v), 5) for v in r] for r in window.tolist()]
    if t.dim() == 1:  # the padding at the end is not part of the vector
        values = [[v for j, v in enumerate(r) if (row + i) * WRAP + col + j < shape[0]] for i, r in enumerate(values)]
    view.update({
        "layout": "wrapped" if t.dim() == 1 else "matrix", "at": at,
        "window": {"row": row, "col": col, "rows": len(values), "cols": window.shape[1],
                   "rows_total": rows_total, "cols_total": cols_total},
        "values": values,
        "row_labels": _labels(row_dim and row_dim["labels"], row, len(values), vocab, cfg),
        "col_labels": _labels(col_dim and col_dim["labels"], col, window.shape[1], None, cfg),
    })
    return view


# ==== tokenizers and JSON ===========================================================================


def _token_text(token: str, algorithm: str | None) -> str:
    """A vocabulary entry as readable text: byte tokens decoded to the text they stand for."""
    if algorithm == "byte_bpe" and token and all(c in CHAR_TO_BYTE for c in token):
        raw = bytes(CHAR_TO_BYTE[c] for c in token)
        return show_token(raw.decode("utf-8", errors="replace")).replace(" ", SPACE)
    return show_token(token)


def _tokenizer(data: dict[str, Any], params: dict[str, str]) -> dict[str, Any]:
    algo = data.get("algorithm")
    vocab: list[str] = data.get("vocab") or []
    specials = data.get("specials") or []
    parts = vocab_parts(algo, vocab, len(specials))
    part_of = {p["id"]: p for p in parts}
    part = params.get("part", "")
    q = params.get("q", "")
    span = range(part_of[part]["start"], part_of[part]["start"] + part_of[part]["count"]) if part in part_of \
        else range(len(vocab))
    ids = [i for i in span if q in vocab[i] or q in _token_text(vocab[i], algo)] if q else list(span)

    def kind(i: int) -> str:
        return next(p["id"] for p in reversed(parts) if i >= p["start"])

    v_off = max(0, int(params.get("offset") or 0))
    entries = []
    for i in ids[v_off:v_off + PAGE]:
        t = vocab[i]
        raw = bytes(CHAR_TO_BYTE[c] for c in t) if algo == "byte_bpe" and all(c in CHAR_TO_BYTE for c in t) else None
        entries.append({"id": i, "stored": t, "text": _token_text(t, algo),
                        "bytes": raw.hex(" ") if raw is not None else None,
                        "special": t in specials, "part": kind(i)})
    return {
        "kind": "tokenizer", "format": data.get("format"), "algorithm": algo,
        "normalizer": data.get("normalizer"), "specials": specials,
        "vocab_size": len(vocab), "parts": parts,
        "vocab": {"offset": v_off, "matches": len(ids), "query": q, "part": part if part in part_of else "",
                  "entries": entries},
    }


def _shrink(v: Any, depth: int = 0) -> Any:
    """A JSON value small enough to show: long lists and strings are cut, with how much is left out."""
    if isinstance(v, dict):
        items = list(v.items())
        out = {str(k): _shrink(x, depth + 1) for k, x in items[:JSON_KEYS]}
        if len(items) > JSON_KEYS:
            out["…"] = f"{len(items) - JSON_KEYS} more keys"
        return out
    if isinstance(v, list | tuple):
        out_l = [_shrink(x, depth + 1) for x in v[:JSON_ITEMS]]
        if len(v) > JSON_ITEMS:
            out_l.append(f"… {len(v) - JSON_ITEMS:,} more items ({len(v):,} in all)")
        return out_l
    if isinstance(v, str) and len(v) > JSON_STRING:
        return v[:JSON_STRING] + f"… ({len(v):,} characters)"
    if isinstance(v, float) and not math.isfinite(v):
        return str(v)
    if isinstance(v, int | float | str | bool) or v is None:
        return v
    return repr(v)[:JSON_STRING]


def _json(f: Path, params: dict[str, str]) -> dict[str, Any]:
    try:
        data = json.loads(f.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, ValueError) as e:
        return {**_raw(f), "note": f"Not valid JSON: {e}"}
    if isinstance(data, dict) and str(data.get("format", "")).startswith("heimgeist-tokenizer"):
        return _tokenizer(data, params)
    return {"kind": "json", "value": _shrink(data)}


# ==== lines, arrays, the rest =======================================================================


def _jsonl(f: Path, params: dict[str, str]) -> dict[str, Any]:
    size = f.stat().st_size
    cursor = max(0, int(params.get("cursor") or 0))
    first = max(1, int(params.get("line") or 1))
    lines = []
    with f.open("rb") as fh:
        fh.seek(cursor)
        for _ in range(PAGE):
            raw = fh.readline()
            if not raw:
                break
            text = raw.decode("utf-8", errors="replace").rstrip("\n")
            lines.append({"number": first + len(lines), "text": text[:LINE_CHARS],
                          "cut": max(0, len(text) - LINE_CHARS)})
        nxt = fh.tell()
    if size <= EXACT_LINES_BYTES:
        with f.open("rb") as fh:
            total, exact = sum(chunk.count(b"\n") for chunk in iter(lambda: fh.read(1 << 20), b"")), True
    else:
        with f.open("rb") as fh:
            head = fh.read(4 << 20)
        total, exact = int(size / max(1, len(head)) * max(1, head.count(b"\n"))), False
    return {"kind": "jsonl", "lines": lines, "total_lines": total, "exact": exact,
            "next": {"cursor": nxt, "line": first + len(lines)} if nxt < size else None}


def _arrays(f: Path) -> dict[str, Any]:
    try:
        loaded = np.load(f, mmap_mode="r", allow_pickle=False)
    except (OSError, ValueError) as e:
        return {**_raw(f), "note": f"Not readable as arrays: {e}"}
    arrays = loaded.items() if hasattr(loaded, "items") else [("array", loaded)]
    out = []
    for name, a in arrays:
        a = np.asarray(a)
        out.append({"name": name, "shape": list(a.shape), "dtype": str(a.dtype), "numel": int(a.size),
                    "first": [x.item() if hasattr(x, "item") else x for x in a.reshape(-1)[:24]]})
    return {"kind": "arrays", "arrays": out}


def _raw(f: Path) -> dict[str, Any]:
    with f.open("rb") as fh:
        head = fh.read(64 << 10)
    try:
        text = head.decode("utf-8")
        return {"kind": "text", "text": text, "cut": f.stat().st_size > len(head)}
    except UnicodeDecodeError:
        chunk = head[:512]
        return {"kind": "binary", "hex": [chunk[i:i + 16].hex(" ") for i in range(0, len(chunk), 16)]}
