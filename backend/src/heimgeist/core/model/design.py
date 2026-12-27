"""Turning the user's settings into a concrete :class:`ModelConfig`.

Most design choices default to ``auto``: Heimgeist picks what suits the model and the data and says
why. An explicit value always wins over the automatic one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from heimgeist.core.model.transformer import ModelConfig, build_on_meta, count_parameters

AUTO = "auto"

LABELS: dict[str, dict[Any, str]] = {
    "positional": {"sinusoidal": "Sinusoidal", "learned": "Learned", "rope": "RoPE (rotary)", "alibi": "ALiBi"},
    "norm": {"layernorm": "LayerNorm", "rmsnorm": "RMSNorm"},
    "norm_position": {"pre": "Pre-norm", "post": "Post-norm"},
    "activation": {"relu": "ReLU", "gelu": "GELU", "swiglu": "SwiGLU"},
    "bias": {True: "On", False: "Off"},
    "tie_embeddings": {True: "On", False: "Off"},
}


@dataclass
class Choice:
    field: str  # the setting's name in its step's config
    step: str  # "embeddings" or "architecture"
    label: str  # human name of the setting
    value: Any  # the concrete value used
    shown: str  # the value as shown to the user
    auto: bool  # picked by Heimgeist
    reason: str


@dataclass
class Design:
    config: ModelConfig
    choices: list[Choice]
    n_params: int

    def choice(self, field: str) -> Choice:
        return next(c for c in self.choices if c.field == field)


def swiglu_ff(d_model: int) -> int:
    """8/3 · d_model rounded up to a multiple of 64: the same parameters as a 4 · d_model two-matrix MLP."""
    return -(-(8 * d_model // 3) // 64) * 64


def auto_dropout(train_tokens: int | None, n_params: int) -> tuple[float, str]:
    if train_tokens is None:
        return 0.1, "A common default; it adapts to your data once the tokenizer is trained."
    ratio = train_tokens / max(1, n_params)
    have = f"{train_tokens:,} training tokens for {n_params:,} parameters ({ratio:.2g} tokens per parameter)"
    if ratio < 1:
        return 0.2, f"{have}: far fewer tokens than parameters, so the model could memorise its data."
    if ratio < 20:
        return 0.1, f"{have}: the text will be read several times, and dropout keeps the model from memorising it."
    return 0.0, (f"{have}: enough text to read it about once, and without repetition dropout only slows "
                 "learning down (Liu et al. 2025).")


def resolve(arch: Any, emb: Any, vocab_size: int, train_tokens: int | None) -> Design:
    """``arch`` and ``emb`` are the Architecture and Embeddings step configs."""
    choices: list[Choice] = []

    def pick(step: str, field: str, label: str, key: str, raw: Any, auto_value: Any, reason: str,
             explicit_reason: str = "Your choice.") -> Any:
        is_auto = raw == AUTO or raw is None
        value = auto_value if is_auto else ({"on": True, "off": False}.get(raw, raw))
        shown = LABELS.get(key, {}).get(value, str(value))
        choices.append(Choice(field, step, label, value, shown, is_auto, reason if is_auto else explicit_reason))
        return value

    positional = pick(
        "embeddings", "positional_encoding", "Positional encoding", "positional", emb.positional_encoding, "rope",
        "Rotary positions (as in LLaMA) add no parameters and encode the distance between tokens, which suits text.",
    )
    tie = pick(
        "embeddings", "tie_embeddings", "Weight tying", "tie_embeddings", emb.tie_embeddings, True,
        f"The output layer reuses the token embeddings: saves {vocab_size:,} × {emb.d_model} = "
        f"{vocab_size * emb.d_model:,} parameters and usually helps small models (GPT-2 does the same).",
    )
    norm = pick(
        "architecture", "norm", "Normalisation", "norm", arch.norm, "rmsnorm",
        "RMSNorm skips centring and shifting: a little cheaper than LayerNorm and just as good (LLaMA, Mistral).",
    )
    norm_position = pick(
        "architecture", "norm_position", "Norm position", "norm_position", arch.norm_position, "pre",
        "Normalising the input of each sub-layer keeps training stable at any depth and without a long warm-up.",
    )
    activation = pick(
        "architecture", "activation", "Activation", "activation", arch.activation, "swiglu",
        "SwiGLU's gate learns which features to let through; at the same size it trains better than ReLU or GELU "
        "(LLaMA, PaLM).",
    )
    ff_auto = swiglu_ff(emb.d_model) if activation == "swiglu" else 4 * emb.d_model
    d_ff = pick(
        "architecture", "d_ff", "Feed-forward size (d_ff)", "d_ff", arch.d_ff, ff_auto,
        f"8/3 × d_model, rounded to a multiple of 64 = {ff_auto}: SwiGLU has three matrices, so this matches the "
        "size of the usual 4 × d_model network." if activation == "swiglu"
        else f"4 × d_model = {ff_auto}, the classic ratio (original Transformer, GPT-2).",
    )
    bias = pick(
        "architecture", "bias", "Bias terms", "bias", arch.bias, False,
        "Recent models drop the bias vectors of linear layers: fewer parameters, slightly more stable training, "
        "no loss in quality.",
    )
    config = ModelConfig(
        vocab_size=vocab_size,
        d_model=emb.d_model,
        n_layers=arch.n_layers,
        n_heads=arch.n_heads,
        d_ff=d_ff,
        max_seq_len=emb.max_seq_len,
        positional=positional,
        norm=norm,
        norm_position=norm_position,
        activation=activation,
        bias=bias,
        tie_embeddings=tie,
    )
    n_params = count_parameters(build_on_meta(config))
    drop_auto, drop_reason = auto_dropout(train_tokens, n_params)
    dropout = pick("architecture", "dropout", "Dropout", "dropout", arch.dropout, drop_auto, drop_reason)
    config = ModelConfig(**{**config.to_json(), "dropout": dropout})
    return Design(config=config, choices=choices, n_params=n_params)
