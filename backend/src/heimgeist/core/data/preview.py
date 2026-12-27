"""One line of the user's data, shown as it is written, with the characters marked that training uses.

The marks are positions in the line itself, so the user sees their own file, not a re-written copy of it:

* ``learned``: the model learns to write this text (a ticked field, an answer)
* ``read``: the model reads this text before what it learns, but is not trained on writing it (a question)
* ``split``: the value that puts the line into training, validation or test

Everything else (other fields, the names of the fields, JSON punctuation) is not used. Each function returns
the line cut into segments, each with its mark (see ``segments``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from json.decoder import JSONDecoder, scanstring
from typing import Any

from heimgeist.core.conversation import message_uses
from heimgeist.core.data.index import cell_text

SHOW_CHARS = 360  # a marked or plain stretch longer than this is shortened in the middle
KEEP_HEAD, KEEP_TAIL = 240, 90

_DECODER = JSONDecoder()
_SPACE = re.compile(r"[ \t\n\r]*")


@dataclass
class Value:
    start: int  # where the value begins in the line (at its opening quote for a string)
    end: int  # just after it
    value: Any

    @property
    def inner(self) -> tuple[int, int]:
        """The characters of a string without its quotes; any other value whole."""
        return (self.start + 1, self.end - 1) if isinstance(self.value, str) else (self.start, self.end)


def _skip(s: str, i: int) -> int:
    m = _SPACE.match(s, i)
    return m.end() if m else i


def _value(s: str, i: int) -> Value:
    try:
        v, end = _DECODER.scan_once(s, i)
    except StopIteration:
        raise ValueError(f"no JSON value at {i}") from None
    return Value(i, end, v)


def object_fields(s: str, i: int = 0) -> dict[str, Value]:
    """Where each field's value of the JSON object at ``i`` stands. A field written twice counts with its last
    value, as json.loads reads it."""
    i = _skip(s, i)
    if s[i : i + 1] != "{":
        raise ValueError("not an object")
    i = _skip(s, i + 1)
    out: dict[str, Value] = {}
    if s[i : i + 1] == "}":
        return out
    while True:
        if s[i : i + 1] != '"':
            raise ValueError("expected a field name")
        key, i = scanstring(s, i + 1)
        i = _skip(s, i)
        if s[i : i + 1] != ":":
            raise ValueError("expected ':'")
        out[key] = v = _value(s, _skip(s, i + 1))
        i = _skip(s, v.end)
        if s[i : i + 1] == "}":
            return out
        if s[i : i + 1] != ",":
            raise ValueError("expected ',' or '}'")
        i = _skip(s, i + 1)


def array_items(s: str, i: int) -> list[Value]:
    """Where each item of the JSON array at ``i`` stands."""
    i = _skip(s, i)
    if s[i : i + 1] != "[":
        raise ValueError("not an array")
    i = _skip(s, i + 1)
    out: list[Value] = []
    if s[i : i + 1] == "]":
        return out
    while True:
        out.append(v := _value(s, i))
        i = _skip(s, v.end)
        if s[i : i + 1] == "]":
            return out
        if s[i : i + 1] != ",":
            raise ValueError("expected ',' or ']'")
        i = _skip(s, i + 1)


# ==== segments ======================================================================================


def _shorten(text: str, mark: str | None) -> list[dict[str, Any]]:
    if len(text) <= SHOW_CHARS:
        return [{"text": text, "mark": mark}]
    cut = len(text) - KEEP_HEAD - KEEP_TAIL
    return [{"text": text[:KEEP_HEAD], "mark": mark}, {"gap": cut, "mark": mark},
            {"text": text[-KEEP_TAIL:], "mark": mark}]


def segments(line: str, marks: list[tuple[int, int, str]]) -> list[dict[str, Any]]:
    """The line cut into stretches, each with its mark (None: not used). ``marks`` must not overlap."""
    out: list[dict[str, Any]] = []
    at = 0
    for start, end, mark in sorted(marks):
        if start > at:
            out += _shorten(line[at:start], None)
        if end > start:
            out += _shorten(line[start:end], mark)
        at = max(at, end)
    if at < len(line):
        out += _shorten(line[at:], None)
    return out


# ==== what a line gives ==============================================================================


def _text(fields: dict[str, Value], name: str, kinds: dict[str, str]) -> str:
    """A field's text as the index makes it (``cell_text``): "" if it is missing or empty."""
    v = fields.get(name)
    return cell_text(v.value, kinds.get(name, "text")) if v is not None else ""


def _split_mark(fields: dict[str, Value], with_split: bool) -> list[tuple[int, int, str]]:
    v = fields.get("split")
    return [(*v.inner, "split")] if with_split and v is not None else []


def texts_preview(line: str, ticked: list[str], kinds: dict[str, str], with_split: bool) -> list[dict[str, Any]]:
    """Every ticked field with a value is one record of its own; the model learns its whole text."""
    fields = object_fields(line)
    marks = [(*fields[n].inner, "learned") for n in ticked if _text(fields, n, kinds)]
    return segments(line, marks + _split_mark(fields, with_split))


def pair_preview(line: str, question: str, answer: str, kinds: dict[str, str], with_split: bool
                 ) -> list[dict[str, Any]]:
    """A question and its answer from the same line: the model reads the question and learns the answer."""
    fields = object_fields(line)
    marks = _split_mark(fields, with_split)
    if _text(fields, question, kinds) and _text(fields, answer, kinds):
        marks += [(*fields[question].inner, "read"), (*fields[answer].inner, "learned")]
    return segments(line, marks)


def messages_preview(line: str, column: str, with_split: bool) -> list[dict[str, Any]]:
    """A list of messages: questions read, answers learned, messages that are left out not marked."""
    fields = object_fields(line)
    marks = _split_mark(fields, with_split)
    v = fields.get(column)
    uses = message_uses(v.value) if v is not None else None
    if v is not None and uses is not None and isinstance(v.value, list):
        for item, use in zip(array_items(line, v.start), uses, strict=True):
            content = object_fields(line, item.start)
            content = content.get("content") or content.get("value")
            if use is not None and content is not None:
                marks.append((*content.inner, use))
    return segments(line, marks)
