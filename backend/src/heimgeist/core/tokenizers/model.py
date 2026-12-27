"""A trained tokenizer: its vocabulary plus what each algorithm needs to cut words into tokens.

Every algorithm shares the same frame: normalise -> pre-tokenise into words -> cut each word into
vocabulary pieces -> look up ids. Only the "cut each word" part differs:

* char       every character is a token
* word       every word is a token (unknown words become <unk>)
* bpe        start from characters, apply the learned merges in the order they were learned
* byte_bpe   the same, but starting from the UTF-8 bytes: nothing is ever unknown
* wordpiece  greedy: take the longest known piece from the left; continuation pieces start with ##
* unigram    choose the most probable split under the learned piece probabilities (Viterbi)
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from heimgeist.core.tokenizers.text import SPACE, Normalizer, pretokenize, restore_spaces

Algorithm = Literal["char", "word", "bpe", "byte_bpe", "wordpiece", "unigram"]

PAD, UNK, BOS, EOS = "<pad>", "<unk>", "<bos>", "<eos>"
# Markers of a conversation: who speaks, and where a turn ends. Only Heimgeist inserts them; typed text never
# becomes one, because pre-tokenising splits "<|user|>" into "<|", "user" and "|>" before any piece is formed.
USER, ASSISTANT, END = "<|user|>", "<|assistant|>", "<|end|>"
SPECIALS = [PAD, UNK, BOS, EOS, USER, ASSISTANT, END]
OLD_SPECIALS = SPECIALS[:4]  # tokenizers trained before the conversation markers start with these only
CONT = "##"  # WordPiece: this piece continues the previous one
CACHE_LIMIT = 300_000


def _bytes_to_chars() -> dict[int, str]:
    """Map every byte to a printable character (as GPT-2 does), so byte tokens can be shown and stored as text.

    Printable bytes stand for themselves, the rest are shifted to unused code points; the space byte is
    shown as ▁ like in the other tokenizers.
    """
    keep = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    table, n = {}, 0
    for b in range(256):
        if b in keep:
            table[b] = chr(b)
        else:
            table[b] = chr(256 + n)
            n += 1
    table[0x20] = SPACE
    return table


BYTE_TO_CHAR = _bytes_to_chars()
CHAR_TO_BYTE = {c: b for b, c in BYTE_TO_CHAR.items()}


def word_to_bytes(word: str) -> str:
    """A pre-tokenised word as a string of byte characters."""
    return "".join(BYTE_TO_CHAR[b] for b in restore_spaces(word).encode("utf-8"))


BASE_LABEL = {"byte_bpe": "Bytes", "bpe": "Characters", "wordpiece": "Characters", "char": "Characters",
              "word": "Words", "unigram": "Pieces"}


def vocab_parts(algorithm: str | None, vocab: list[str], n_specials: int) -> list[dict[str, Any]]:
    """What a vocabulary is made of, in id order: the special tokens, the pieces training starts from (the
    256 bytes, or the characters), and for the BPE family the tokens its merges added after them. Each part is
    {id, label, start, count}; ids start..start+count-1 belong to it."""
    rest = vocab[n_specials:]
    if algorithm == "byte_bpe":
        base = min(256, len(rest))
    elif algorithm == "bpe":
        base = next((i for i, t in enumerate(rest) if len(t) > 1), len(rest))
    elif algorithm == "wordpiece":  # characters, first letters with their space, then ##characters
        def start(t: str) -> bool:
            return len(t) == 1 or (len(t) == 2 and t[0] == SPACE) or (t.startswith(CONT) and len(t) == len(CONT) + 1)
        base = next((i for i, t in enumerate(rest) if not start(t)), len(rest))
    else:  # char, word, unigram: no merges, everything after the specials is learned as it is
        base = len(rest)
    parts = [{"id": "special", "label": "Special", "start": 0, "count": n_specials},
             {"id": "base", "label": BASE_LABEL.get(algorithm or "", "Base"), "start": n_specials, "count": base}]
    if base < len(rest):
        parts.append({"id": "learned", "label": "Merges", "start": n_specials + base, "count": len(rest) - base})
    return parts


@dataclass
class Tokenizer:
    algorithm: Algorithm
    normalizer: Normalizer
    vocab: list[str]  # id -> token; the first entries are SPECIALS
    merges: list[tuple[str, str]] = field(default_factory=list)  # bpe, byte_bpe, wordpiece: in learned order
    scores: dict[str, float] = field(default_factory=dict)  # unigram: log probability per piece

    def __post_init__(self) -> None:
        self.ids = {t: i for i, t in enumerate(self.vocab)}
        self.unk_id = self.ids[UNK]
        self.ranks = {pair: i for i, pair in enumerate(self.merges)}
        self.max_piece = max((len(t) for t in self.vocab), default=1)
        self._cache: dict[str, list[str]] = {}

    @property
    def size(self) -> int:
        return len(self.vocab)

    @property
    def specials(self) -> list[str]:
        """The special tokens this tokenizer starts with: SPECIALS, or OLD_SPECIALS if it was trained before
        the conversation markers existed."""
        return SPECIALS if self.vocab[: len(SPECIALS)] == SPECIALS else OLD_SPECIALS

    @property
    def n_specials(self) -> int:
        return len(self.specials)

    @property
    def has_conversation_tokens(self) -> bool:
        return self.specials == SPECIALS

    # ---- encoding ----------------------------------------------------------------------------------

    def split_word(self, word: str) -> list[str]:
        """The pieces of one pre-tokenised word. Pieces not in the vocabulary map to <unk> in encode()."""
        cached = self._cache.get(word)
        if cached is not None:
            return cached
        match self.algorithm:
            case "char":
                pieces = list(word)
            case "word":
                pieces = [word]
            case "bpe":
                pieces = self._apply_merges(list(word))
            case "byte_bpe":
                pieces = self._apply_merges(list(word_to_bytes(word)))
            case "wordpiece":
                pieces = self._wordpiece(word)
            case "unigram":
                pieces = self._viterbi(word)
        if len(self._cache) >= CACHE_LIMIT:
            self._cache.clear()
        self._cache[word] = pieces
        return pieces

    def tokenize(self, text: str) -> list[str]:
        out: list[str] = []
        for w in pretokenize(self.normalizer(text)):
            out.extend(self.split_word(w))
        return out

    def encode(self, text: str) -> list[int]:
        ids, unk = self.ids, self.unk_id
        return [ids.get(p, unk) for p in self.tokenize(text)]

    def decode(self, ids: list[int]) -> str:
        pieces = [self.vocab[i] for i in ids if 0 <= i < len(self.vocab)]
        pieces = [p for p in pieces if p not in (PAD, BOS, EOS)]
        if self.algorithm == "byte_bpe":
            data = bytearray()
            for p in pieces:
                if p == UNK:
                    data.extend("�".encode())
                else:
                    data.extend(CHAR_TO_BYTE[c] for c in p)
            return data.decode("utf-8", errors="replace")
        if self.algorithm == "wordpiece":
            pieces = [p[len(CONT) :] if p.startswith(CONT) else p for p in pieces]
        return restore_spaces("".join(pieces))

    def _apply_merges(self, symbols: list[str]) -> list[str]:
        ranks = self.ranks
        while len(symbols) > 1:
            best, best_rank = None, None
            for pair in zip(symbols, symbols[1:], strict=False):
                r = ranks.get(pair)
                if r is not None and (best_rank is None or r < best_rank):
                    best, best_rank = pair, r
            if best is None:
                break
            a, b = best
            merged, i = [], 0
            while i < len(symbols):
                if i + 1 < len(symbols) and symbols[i] == a and symbols[i + 1] == b:
                    merged.append(a + b)
                    i += 2
                else:
                    merged.append(symbols[i])
                    i += 1
            symbols = merged
        return symbols

    def _wordpiece(self, word: str) -> list[str]:
        pieces, start, n = [], 0, len(word)
        while start < n:
            end = min(n, start + self.max_piece)
            piece = None
            while end > start:
                sub = word[start:end] if start == 0 else CONT + word[start:end]
                if sub in self.ids:
                    piece = sub
                    break
                end -= 1
            if piece is None:
                return [UNK]  # as in BERT: a word that cannot be built from known pieces is unknown as a whole
            pieces.append(piece)
            start = end
        return pieces

    def _viterbi(self, word: str) -> list[str]:
        scores, n = self.scores, len(word)
        unk_score = min(scores.values(), default=0.0) - 10.0
        best = [0.0] + [-math.inf] * n
        back = [0] * (n + 1)
        for end in range(1, n + 1):
            for start in range(max(0, end - self.max_piece), end):
                s = scores.get(word[start:end])
                if s is None:
                    if end - start != 1:
                        continue
                    s = unk_score  # an unknown single character: allowed, but expensive
                v = best[start] + s
                if v > best[end]:
                    best[end], back[end] = v, start
        pieces, end = [], n
        while end > 0:
            pieces.append(word[back[end] : end])
            end = back[end]
        return pieces[::-1]

    # ---- storage -----------------------------------------------------------------------------------

    def to_json(self) -> dict[str, Any]:
        return {
            "format": "heimgeist-tokenizer/1",
            "algorithm": self.algorithm,
            "normalizer": {"lowercase": self.normalizer.lowercase, "unicode_form": self.normalizer.unicode_form},
            "specials": self.specials,
            "vocab": self.vocab,
            "merges": [list(m) for m in self.merges],
            "scores": self.scores,
        }

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_json(), ensure_ascii=False))

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> Tokenizer:
        return cls(
            algorithm=d["algorithm"],
            normalizer=Normalizer(**d["normalizer"]),
            vocab=d["vocab"],
            merges=[(a, b) for a, b in d.get("merges", [])],
            scores=d.get("scores", {}),
        )

    @classmethod
    def load(cls, path: Path) -> Tokenizer:
        return cls.from_json(json.loads(path.read_text()))
