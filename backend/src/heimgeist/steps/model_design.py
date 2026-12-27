"""What the model steps (Embeddings, Architecture) need to know about the project: vocabulary size, amount
of training text, and the resolved design."""

from __future__ import annotations

import json
from typing import Any

from heimgeist.core.model.design import Design, resolve
from heimgeist.steps.base import Option, StepContext
from heimgeist.steps.tokenizer import USES_VOCAB_SIZE, trained_vocab_sizes

CHAR_VOCAB_ESTIMATE = 300


def vocab_size(ctx: StepContext) -> tuple[int, bool]:
    """The vocabulary size and whether it is the real one (trained tokenizer) or the requested one."""
    trained = trained_vocab_sizes(ctx)
    if trained:
        return max(trained.values()), True
    tok = ctx.config("tokenizer")
    if tok is None:
        return 10_000, False
    return (tok.vocab_size if tok.algorithm in USES_VOCAB_SIZE else CHAR_VOCAB_ESTIMATE), False


def train_tokens(ctx: StepContext) -> int | None:
    """Tokens in the training split, measured by the trained tokenizer (None until it is trained)."""
    d = ctx.output("tokenizer")
    if d is None or ctx.output_outdated("tokenizer") or not (d / "stats.json").is_file():
        return None
    st = json.loads((d / "stats.json").read_text())
    return sum(f["train"]["tokens"] for f in st["per_field"].values())


def design(ctx: StepContext, arch: Any = None, emb: Any = None) -> Design:
    """Raises ValueError if the settings do not fit together (e.g. d_model not divisible by the heads)."""
    return resolve(
        arch or ctx.config("architecture"), emb or ctx.config("embeddings"), vocab_size(ctx)[0], train_tokens(ctx)
    )


def auto_pick(ctx: StepContext, step_id: str, field: str, arch: Any = None, emb: Any = None) -> Any:
    """The choice Heimgeist would make for one field on automatic (the other settings as they are), or None."""
    arch, emb = arch or ctx.config("architecture"), emb or ctx.config("embeddings")
    reset: Any = None if field in ("d_ff", "dropout") else "auto"
    if step_id == "architecture":
        arch = arch.model_copy(update={field: reset})
    else:
        emb = emb.model_copy(update={field: reset})
    try:
        return design(ctx, arch, emb).choice(field)
    except ValueError:
        return None


def auto_choice(ctx: StepContext, step_id: str, field: str, arch: Any = None, emb: Any = None) -> str | None:
    """What Heimgeist would pick for one field if it were on automatic, as shown."""
    c = auto_pick(ctx, step_id, field, arch, emb)
    return c.shown if c else None


def auto_options(ctx: StepContext, step_id: str, field: str, choices: dict[str, str], arch: Any = None,
                 emb: Any = None) -> list[Option]:
    """Choices of a design field: 'Automatic (what Heimgeist would pick)' first, then the explicit values."""
    c = auto_pick(ctx, step_id, field, arch, emb)
    numeric = field in ("d_ff", "dropout")
    auto = Option(value=None if numeric else "auto",
                  label=f"Automatic ({c.shown})" if c else "Automatic",
                  resolved=c.value if c and numeric else None, why=c.reason if c else None)
    return [auto, *(Option(value=k, label=v) for k, v in choices.items())]
