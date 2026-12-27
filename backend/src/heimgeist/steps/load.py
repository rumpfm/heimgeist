"""Loading a saved checkpoint's model and tokenizer, cached, for the chat window and the test sets."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import torch

from heimgeist.core import versions
from heimgeist.core.model.transformer import ModelConfig, Transformer
from heimgeist.core.tokenizers.model import Tokenizer
from heimgeist.steps.architecture import load_tokenizer
from heimgeist.steps.base import StepNotReady


def file_mtime(path: Path) -> float:
    if path.is_dir():
        return max((f.stat().st_mtime for f in path.iterdir()), default=0.0)
    return path.stat().st_mtime if path.exists() else 0.0


@lru_cache(maxsize=2)
def _cached_model(train_dir: str, mtime: float) -> Transformer:
    info = json.loads((Path(train_dir) / "training.json").read_text())
    model = Transformer(ModelConfig(**info["model_config"]))
    model.load_state_dict(torch.load(Path(train_dir) / "model.pt", weights_only=True))
    model.eval()
    return model


def load_trained_model(train_dir: Path) -> Transformer:
    return _cached_model(str(train_dir), file_mtime(train_dir / "model.pt"))


@lru_cache(maxsize=2)
def cached_tokenizer(tok_dir: str, mtime: float) -> Tokenizer:
    return load_tokenizer(Path(tok_dir))


def checkpoint(run_dir: Path, vid: str) -> tuple[Path, Transformer, Tokenizer]:
    """A checkpoint's folder, model and its own tokenizer."""
    vdir = versions.version_dir(run_dir, vid)
    if not (vdir / "model.pt").is_file():
        raise StepNotReady("This checkpoint has no weights any more.")
    model = load_trained_model(vdir)
    tok_dir = vdir / "tokenizer"
    tok = cached_tokenizer(str(tok_dir), file_mtime(tok_dir))
    if len(tok.vocab) != model.cfg.vocab_size:
        raise StepNotReady("The tokenizer saved with this checkpoint does not fit its weights.")
    return vdir, model, tok
