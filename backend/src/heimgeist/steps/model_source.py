"""Where a project's model comes from.

A project trained from scratch builds its tokenizer and model in steps 2-4 (Tokenizer, Embeddings,
Architecture). A fine-tune project takes them over from a base model in its Base model step. Training,
Evaluation and Export ask this module instead of reading those steps' folders directly.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from heimgeist.core.model.transformer import ModelConfig
from heimgeist.steps.base import StepContext

BASE = "base"  # step id of the Base model step
BASE_INFO = "base.json"
MANIFEST = "tokenizer.json"  # same manifest layout as the Tokenizer step writes


def is_finetune(ctx: StepContext) -> bool:
    return ctx.project.kind == "finetune"


def tokenizer_step(ctx: StepContext) -> str:
    return BASE if is_finetune(ctx) else "tokenizer"


def model_step(ctx: StepContext) -> str:
    """The step whose output training starts from."""
    return BASE if is_finetune(ctx) else "architecture"


def tokenizer_dir_at(root: Path) -> Path:
    """Tokenizer folder inside a project's artifacts folder, for code that only has the folder."""
    base = root / BASE
    return base if (base / MANIFEST).is_file() else root / "tokenizer"


def start_weights(root: Path, finetune: bool) -> Path:
    return root / BASE / "model.pt" if finetune else root / "architecture" / "initial_weights.pt"


def base_info(ctx_or_root: StepContext | Path) -> dict[str, Any] | None:
    """What the Base model step recorded about the base (None until it has run)."""
    if isinstance(ctx_or_root, Path):
        f = ctx_or_root / BASE / BASE_INFO
    else:
        d = ctx_or_root.output(BASE)
        if d is None:
            return None
        f = d / BASE_INFO
    return json.loads(f.read_text()) if f.is_file() else None


def ready(ctx: StepContext) -> bool:
    """The model to train exists and matches the current settings."""
    step = model_step(ctx)
    return ctx.output(step) is not None and not ctx.output_outdated(step)


def not_ready_message(ctx: StepContext) -> str:
    if is_finetune(ctx):
        return "Take over the base model in the Base model step first: fine-tuning starts from it."
    return "Build the model in step 4 first: training starts from the model and its starting weights."


def train_tokens(ctx: StepContext) -> int | None:
    """Tokens in the training split, measured by the project's tokenizer (None until it exists)."""
    step = tokenizer_step(ctx)
    d = ctx.output(step)
    if d is None or ctx.output_outdated(step) or not (d / "stats.json").is_file():
        return None
    st = json.loads((d / "stats.json").read_text())
    return sum(f["train"]["tokens"] for f in st["per_field"].values())


def model_config(ctx: StepContext) -> ModelConfig:
    """The architecture to train. Raises ValueError if it cannot be determined yet."""
    if is_finetune(ctx):
        info = base_info(ctx)
        if info is None:
            raise ValueError("Take over the base model in the Base model step first.")
        return ModelConfig(**info["model_config"])
    from heimgeist.steps import model_design

    return model_design.design(ctx).config


def context_length(ctx: StepContext) -> int | None:
    if is_finetune(ctx):
        info = base_info(ctx)
        return info["model_config"]["max_seq_len"] if info else None
    emb = ctx.config("embeddings")
    return emb.max_seq_len if emb else None


def d_model(ctx: StepContext) -> int | None:
    if is_finetune(ctx):
        info = base_info(ctx)
        return info["model_config"]["d_model"] if info else None
    emb = ctx.config("embeddings")
    return emb.d_model if emb else None
