"""The one file format Heimgeist accepts: JSON Lines (.jsonl), one JSON object per line.

The format is decided by the file extension. Files must be UTF-8 (a byte order mark is allowed).
The rules here are what the in-app format guide (``FORMAT_HELP`` in steps/data.py) explains to the
user, so keep both in sync.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from heimgeist.core.data.table import Table, build_table

Format = Literal["jsonl"]

EXTENSIONS: dict[str, Format] = {".jsonl": "jsonl"}
SPLIT_NAMES = ("train", "valid", "test")  # the only values of a split field, and the only file name endings
MAX_WARNED_LINES = 5


class FormatError(ValueError):
    """The file cannot be read as the given format; the message is shown to the user."""


def detect_format(path: Path) -> Format | None:
    return EXTENSIONS.get(path.suffix.lower())


def read_text(path: Path) -> str:
    """The file's text; anything but UTF-8 is refused with a message that says where it went wrong."""
    data = path.read_bytes()
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        line = data[: exc.start].count(b"\n") + 1
        raise FormatError(
            f"{path.name} is not UTF-8 (first invalid byte in line {line}). Save it as UTF-8 and upload it "
            "again: most editors offer this under 'Save as' → 'Encoding'."
        ) from None


def _lines(text: str) -> list[str]:
    # Split on line breaks only: str.splitlines() also breaks on rare Unicode separators inside sentences.
    return text.replace("\r\n", "\n").replace("\r", "\n").split("\n")


def _shown(lines: list[int]) -> str:
    return ", ".join(map(str, lines[:MAX_WARNED_LINES])) + (" …" if len(lines) > MAX_WARNED_LINES else "")


def _flatten(v: Any) -> Any:
    return json.dumps(v, ensure_ascii=False) if isinstance(v, dict | list) else v


def read_jsonl(path: Path) -> Table:
    """One JSON object per line."""
    text = read_text(path)
    if text.lstrip().startswith("["):
        raise FormatError(
            f"{path.name} is a JSON array, not JSON Lines. Write one object per line instead, e.g. "
            '{"text": "…"}, without the surrounding [ ] and without commas between the lines.'
        )
    records: list[dict[str, Any]] = []
    bad: list[int] = []
    warnings: list[str] = []
    for line_no, line in enumerate(_lines(text), start=1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            bad.append(line_no)
            continue
        if isinstance(obj, dict):
            records.append(obj)
        else:
            bad.append(line_no)
    if bad and not records:
        raise FormatError(
            f"{path.name} has no line with a JSON object. Each line must be one complete object, e.g. "
            '{"text": "…"}; a JSON array or an object spread over several lines is not JSON Lines.'
        )
    if bad:
        warnings.append(f"{len(bad)} line(s) of {path.name} are not JSON objects and were skipped: line {_shown(bad)}.")
    keys: list[str] = []
    for r in records:
        for k in r:
            if k not in keys:
                keys.append(k)
    nested = [k for k in keys if any(isinstance(r.get(k), dict | list) for r in records[:1000])]
    if nested:
        warnings.append(nested_warning(nested))
    columns = {k: [_flatten(r.get(k)) for r in records] for k in keys}
    return build_table(columns, "jsonl", warnings)


def split_from_filename(path: Path) -> str | None:
    """'stories_train.jsonl' -> train, 'stories_valid.jsonl' -> valid, 'code_test_part2.jsonl' -> test: one of the
    parts of the name between underscores is the part of the split. Any other name gives None."""
    parts = path.name.removesuffix(path.suffix).split("_")
    return next((p for p in parts if p in SPLIT_NAMES), None) if len(parts) > 1 else None


def nested_warning(fields: list[str]) -> str:
    """The warning for fields whose values are objects or lists (kept as JSON text)."""
    return f"Field(s) {', '.join(fields)} contain nested objects or lists and are kept as JSON text."
