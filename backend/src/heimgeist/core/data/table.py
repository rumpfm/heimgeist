"""A small column-oriented table that every data format is read into, with column type detection."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

import numpy as np

Kind = Literal["text", "numeric", "datetime", "empty"]

MISSING = {"", "na", "n/a", "nan", "null", "none", "-"}
TYPE_THRESHOLD = 0.98  # share of non-missing values that must parse for numeric/datetime

DATETIME_FORMATS = [
    "%d.%m.%Y %H:%M:%S",
    "%d.%m.%Y %H:%M",
    "%d.%m.%Y",
    "%m/%d/%Y %H:%M:%S",
    "%m/%d/%Y %H:%M",
    "%m/%d/%Y",
    "%d/%m/%Y %H:%M:%S",
    "%d/%m/%Y %H:%M",
    "%d/%m/%Y",
    "%Y/%m/%d %H:%M:%S",
    "%Y/%m/%d",
]


@dataclass
class Table:
    """Text columns are lists (None = missing); numeric columns are float arrays (NaN = missing);
    datetime columns are datetime64[s] arrays (NaT = missing)."""

    columns: dict[str, Any]
    kinds: dict[str, Kind]
    format: str
    warnings: list[str] = field(default_factory=list)

    @property
    def n_rows(self) -> int:
        return len(next(iter(self.columns.values()), []))

    def names(self, kind: Kind | None = None) -> list[str]:
        return [n for n in self.columns if kind is None or self.kinds[n] == kind]

    def missing(self, name: str) -> int:
        col = self.columns[name]
        if self.kinds[name] == "numeric":
            return int(np.isnan(col).sum())
        if self.kinds[name] == "datetime":
            return int(np.isnat(col).sum())
        return sum(1 for v in col if v is None)

    def rows(self, start: int = 0, stop: int | None = None) -> list[dict[str, Any]]:
        """Rows as JSON-friendly dicts (for previews)."""
        stop = self.n_rows if stop is None else min(stop, self.n_rows)
        return [{n: json_value(col[i]) for n, col in self.columns.items()} for i in range(start, stop)]


def json_value(v: Any) -> Any:
    if isinstance(v, np.datetime64):
        return None if np.isnat(v) else str(v).replace("T", " ")
    if isinstance(v, np.floating | float):
        return None if np.isnan(v) else float(v)
    return v


def _is_missing(v: Any) -> bool:
    if v is None:
        return True
    if isinstance(v, float) and math.isnan(v):
        return True
    return isinstance(v, str) and v.strip().lower() in MISSING


def _to_float(v: Any) -> float | None:
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, int | float):
        return float(v)
    try:
        return float(str(v).strip().replace("−", "-"))
    except ValueError:
        return None


def _datetime_parser(sample: list[str]):
    """Find one format that parses (almost) all sample values; returns a parse function or None."""

    def iso(s: str) -> datetime | None:
        try:
            return datetime.fromisoformat(s.strip())
        except ValueError:
            return None

    def fmt_parser(fmt: str):
        def parse(s: str) -> datetime | None:
            try:
                return datetime.strptime(s.strip(), fmt)
            except ValueError:
                return None

        return parse

    candidates = [iso] + [fmt_parser(f) for f in DATETIME_FORMATS]
    for parse in candidates:
        ok = sum(1 for s in sample if parse(s) is not None)
        if ok >= TYPE_THRESHOLD * len(sample):
            return parse
    return None


def infer_column(name: str, raw: list[Any], warnings: list[str]) -> tuple[Kind, list[Any]]:
    """Detect a column's type and convert its values; missing values become None."""
    present = [v for v in raw if not _is_missing(v)]
    if not present:
        return "empty", [None] * len(raw)

    if all(isinstance(v, datetime) for v in present):
        return "datetime", _dt_array([None if _is_missing(v) else v for v in raw])

    numbers = [_to_float(v) for v in present[:5000]]
    if sum(x is not None for x in numbers) >= TYPE_THRESHOLD * len(numbers):
        values = [None if _is_missing(v) else _to_float(v) for v in raw]
        bad = sum(1 for v, x in zip(raw, values, strict=True) if x is None and not _is_missing(v))
        if bad:
            warnings.append(f"Column '{name}': {bad} value(s) are not numbers and are treated as missing.")
        return "numeric", np.array([np.nan if x is None else x for x in values], dtype=np.float64)

    strings = [str(v) for v in present]
    # Dates need digits and a separator; skip the costly check for ordinary text.
    if all(any(c.isdigit() for c in s) for s in strings[:50]):
        parse = _datetime_parser(strings[:200])
        if parse:
            values = [None if _is_missing(v) else parse(str(v)) for v in raw]
            bad = sum(1 for v, x in zip(raw, values, strict=True) if x is None and not _is_missing(v))
            if bad:
                warnings.append(f"Column '{name}': {bad} value(s) are not valid dates and are treated as missing.")
            return "datetime", _dt_array(values)

    return "text", [None if _is_missing(v) else str(v) for v in raw]


def _dt_array(values: list[datetime | None]) -> np.ndarray:
    return np.array(
        [np.datetime64("NaT") if v is None else np.datetime64(v.replace(tzinfo=None), "s") for v in values],
        dtype="datetime64[s]",
    )


def build_table(
    columns: dict[str, list[Any]], fmt: str, warnings: list[str] | None = None, infer: bool = True
) -> Table:
    warnings = warnings if warnings is not None else []
    out: dict[str, list[Any]] = {}
    kinds: dict[str, Kind] = {}
    for name, raw in columns.items():
        if infer:
            kinds[name], out[name] = infer_column(name, raw, warnings)
        else:
            kinds[name], out[name] = "text", [None if _is_missing(v) else v for v in raw]
    return Table(columns=out, kinds=kinds, format=fmt, warnings=warnings)
