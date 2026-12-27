"""Views that show, on the user's own records, what the model reads, what it predicts and what is scored.

Used by Training (what the model learns from) and Evaluation (what is measured). They encode a record exactly as
training and evaluation do (core/tokenfile.record_tokens), so what is shown is what happens.
"""

from __future__ import annotations

from typing import Any

from heimgeist.core.conversation import is_conversation
from heimgeist.core.tokenfile import record_tokens
from heimgeist.core.tokenizers.model import Tokenizer

SHOWN_TOKENS = 400  # a longer record is cut in the view
CONTEXT_PIECES = 6  # tokens of what the model has read, shown before each prediction


def piece(tok: Tokenizer, i: int) -> tuple[str, bool]:
    """A token as text, and whether it is a special token (shown boxed)."""
    v = tok.vocab[i]
    if v in tok.specials:
        return v, True
    return tok.decode([i]), False


def record_view(tok: Tokenizer, record: dict[str, Any]) -> dict[str, Any]:
    """One record token by token, as a window of the token_windows panel: [text, scored, special] per token."""
    ids, mask = record_tokens(tok, record)
    shown = [[*_pair(tok, i, m)] for i, m in zip(ids[:SHOWN_TOKENS], mask[:SHOWN_TOKENS], strict=True)]
    return {"tokens": shown, "learned": sum(mask), "total": len(ids), "cut": len(ids) > SHOWN_TOKENS}


def _pair(tok: Tokenizer, i: int, m: int) -> tuple[str, int, int]:
    text, special = piece(tok, i)
    return text, int(m), int(special)


def prediction_rows(tok: Tokenizer, record: dict[str, Any]) -> list[dict[str, Any]]:
    """Some of the predictions training makes on a record: what the model has read, the token it must predict
    next, and whether that prediction is scored. For a question and its answer: the start of the question, the
    first tokens of the answer, its end and the end of the record."""
    ids, mask = record_tokens(tok, record)
    n = len(ids)
    if is_conversation(record):
        first = next((k for k, m in enumerate(mask) if m), n - 1)  # the first token of the answer
        picks = [1, 2, first - 1, first, first + 1, first + 2, first + 3, first + 4, n - 2, n - 1]
    else:
        picks = list(range(1, 9)) + [n - 1]
    rows = []
    for k in sorted({k for k in picks if 0 < k < n}):  # predicting token k after reading tokens 0..k-1
        context = "".join(piece(tok, i)[0] for i in ids[max(0, k - CONTEXT_PIECES) : k])
        rows.append({
            "reads": ("…" if k > CONTEXT_PIECES else "") + context.replace("\n", "↵"),
            "predicts": visible(piece(tok, ids[k])[0]),
            "scored": "yes" if mask[k] else "no, only read",
            "highlight": bool(mask[k]),
        })
    return rows


def visible(text: str) -> str:
    """A single token with its spaces and line breaks made visible: ␣ for a space, ↵ for a line break."""
    return text.replace(" ", "␣").replace("\n", "↵")
