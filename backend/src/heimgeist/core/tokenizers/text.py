"""Normalisation and pre-tokenisation, shared by every tokenizer.

Pre-tokenisation cuts text into *words* before any vocabulary is learned: letters, single digits,
punctuation runs and whitespace become separate pieces. A space in front of a word stays attached to it
and is written as ``▁`` (as in SentencePiece), so ``"Hello world"`` becomes ``["Hello", "▁world"]`` and
decoding is simply "join the pieces and turn ▁ back into spaces". Subword algorithms never merge across
these boundaries, which keeps their vocabularies made of meaningful pieces.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

SPACE = "▁"  # U+2581, marks "a space was here"

# GPT-2-style split: optional leading space + letters | a single digit | punctuation | whitespace runs.
# `\s+(?!\S)` leaves the last space of a run to the next word, so "a  b" -> "a", " ", " b".
PRETOKEN_RE = re.compile(r" ?[^\W\d_]+| ?\d| ?[^\s\w]+| ?_+|\s+(?!\S)|\s+")

UnicodeForm = Literal["none", "nfc", "nfkc"]


@dataclass(frozen=True)
class Normalizer:
    lowercase: bool = False
    unicode_form: UnicodeForm = "nfc"

    def __call__(self, text: str) -> str:
        if self.unicode_form != "none":
            text = unicodedata.normalize(self.unicode_form.upper(), text)
        if self.lowercase:
            text = text.lower()
        return text


def pretokenize(text: str) -> list[str]:
    """Split normalised text into words; spaces become ``▁``. Joining the result gives the text back."""
    return [m.replace(" ", SPACE) for m in PRETOKEN_RE.findall(text)]


def restore_spaces(text: str) -> str:
    return text.replace(SPACE, " ")


def word_counts(texts: Iterable[str], normalizer: Normalizer) -> Counter[str]:
    """How often each pre-tokenised word occurs. Tokenizers are trained on these counts, not on raw text."""
    counts: Counter[str] = Counter()
    for t in texts:
        counts.update(pretokenize(normalizer(t)))
    return counts


def char_counts(words: Counter[str]) -> Counter[str]:
    chars: Counter[str] = Counter()
    for w, n in words.items():
        for c in w:
            chars[c] += n
    return chars


def show_token(piece: str) -> str:
    """Make whitespace and control characters visible in the GUI."""
    out = []
    for c in piece:
        if c == "\n":
            out.append("↵")
        elif c == "\t":
            out.append("⇥")
        elif unicodedata.category(c).startswith("C") or (c.isspace() and c != " "):
            out.append(f"<U+{ord(c):04X}>")
        else:
            out.append(c)
    return "".join(out)
