"""A decoder-only transformer (GPT style), written out piece by piece.

PyTorch provides tensors, autograd and ``nn.Module`` bookkeeping; every layer of the model itself
(embeddings, positions, normalisation, attention, feed-forward) is implemented here, so each piece is
visible and can be swapped through :class:`ModelConfig`.

Shapes: B = batch size, T = sequence length, D = d_model, H = heads, Dh = D / H, V = vocabulary size.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Literal

import torch
from torch import Tensor, nn

Positional = Literal["sinusoidal", "learned", "rope", "alibi"]
Norm = Literal["layernorm", "rmsnorm"]
NormPosition = Literal["pre", "post"]
Activation = Literal["relu", "gelu", "swiglu"]

INIT_STD = 0.02  # GPT-2


@dataclass(frozen=True)
class ModelConfig:
    """Every decision that shapes the model, with nothing left on 'automatic'."""

    vocab_size: int
    d_model: int
    n_layers: int
    n_heads: int
    d_ff: int
    max_seq_len: int
    positional: Positional = "rope"
    norm: Norm = "rmsnorm"
    norm_position: NormPosition = "pre"
    activation: Activation = "swiglu"
    bias: bool = False
    dropout: float = 0.0
    tie_embeddings: bool = True

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads}).")
        if self.positional in ("sinusoidal", "rope") and self.head_dim_or_model % 2:
            raise ValueError("Sinusoidal and rotary positions need an even number of dimensions.")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def head_dim_or_model(self) -> int:
        return self.head_dim if self.positional == "rope" else self.d_model

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


# ==== building blocks ===============================================================================


class Linear(nn.Module):
    """y = x W^T (+ b)."""

    def __init__(self, d_in: int, d_out: int, bias: bool, std: float = INIT_STD):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(d_out, d_in))
        self.bias = nn.Parameter(torch.zeros(d_out)) if bias else None
        nn.init.normal_(self.weight, 0.0, std)

    def forward(self, x: Tensor) -> Tensor:
        y = x @ self.weight.T
        return y + self.bias if self.bias is not None else y


class LayerNorm(nn.Module):
    """Subtract the mean, divide by the standard deviation, then scale and shift (Ba et al., 2016)."""

    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))
        self.bias = nn.Parameter(torch.zeros(d))

    def forward(self, x: Tensor) -> Tensor:
        mean = x.mean(-1, keepdim=True)
        var = x.var(-1, keepdim=True, unbiased=False)
        return (x - mean) / torch.sqrt(var + self.eps) * self.weight + self.bias


class RMSNorm(nn.Module):
    """Divide by the root mean square only, then scale: no centring, no shift (Zhang & Sennrich, 2019)."""

    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: Tensor) -> Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def make_norm(cfg: ModelConfig) -> nn.Module:
    return RMSNorm(cfg.d_model) if cfg.norm == "rmsnorm" else LayerNorm(cfg.d_model)


def sinusoidal_table(n: int, d: int) -> Tensor:
    """Fixed position vectors from sine and cosine waves of falling frequency (Vaswani et al., 2017)."""
    pos = torch.arange(n, dtype=torch.float32)[:, None]
    freq = torch.exp(-math.log(10_000.0) * torch.arange(0, d, 2, dtype=torch.float32) / d)
    table = torch.zeros(n, d)
    table[:, 0::2] = torch.sin(pos * freq)
    table[:, 1::2] = torch.cos(pos * freq)
    return table


def rope_tables(n: int, dh: int, base: float = 10_000.0) -> tuple[Tensor, Tensor]:
    """cos/sin of the rotation angle for every position and pair of dimensions (Su et al., 2021)."""
    freq = base ** (-torch.arange(0, dh, 2, dtype=torch.float32) / dh)
    angles = torch.arange(n, dtype=torch.float32)[:, None] * freq  # (T, Dh/2)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate each pair of dimensions (x1, x2) of queries/keys by its position's angle."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out


def alibi_slopes(n_heads: int) -> Tensor:
    """One slope per head: a geometric sequence, so heads look at different distances (Press et al., 2021)."""
    return torch.tensor([2.0 ** (-8.0 * (h + 1) / n_heads) for h in range(n_heads)])


class Attention(nn.Module):
    """Causal multi-head self-attention: every token looks at itself and the tokens before it."""

    def __init__(self, cfg: ModelConfig, out_std: float):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.q = Linear(d, d, cfg.bias)
        self.k = Linear(d, d, cfg.bias)
        self.v = Linear(d, d, cfg.bias)
        self.out = Linear(d, d, cfg.bias, std=out_std)
        self.drop = nn.Dropout(cfg.dropout)
        self.last_weights: Tensor | None = None  # kept when tracing, for inspection

    def forward(self, x: Tensor, pos: dict[str, Tensor], keep_weights: bool = False) -> Tensor:
        b, t, d = x.shape
        h, dh = self.cfg.n_heads, self.cfg.head_dim
        # (B, T, D) -> (B, H, T, Dh): each head gets its own slice of the vector
        q, k, v = (proj(x).view(b, t, h, dh).transpose(1, 2) for proj in (self.q, self.k, self.v))
        if self.cfg.positional == "rope":
            cos, sin = pos["cos"][:t], pos["sin"][:t]
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        scores = q @ k.transpose(-2, -1) / math.sqrt(dh)  # (B, H, T, T): how well token i matches token j
        if self.cfg.positional == "alibi":
            idx = torch.arange(t, device=x.device)
            distance = (idx[:, None] - idx[None, :]).clamp(min=0).to(scores.dtype)
            scores = scores - pos["slopes"].to(scores.dtype)[:, None, None] * distance
        future = torch.ones(t, t, dtype=torch.bool, device=x.device).triu(1)
        scores = scores.masked_fill(future, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        if keep_weights:
            self.last_weights = weights.detach()
        y = self.drop(weights) @ v  # (B, H, T, Dh)
        return self.out(y.transpose(1, 2).reshape(b, t, d))


class FeedForward(nn.Module):
    """Two linear layers with a non-linearity in between; SwiGLU adds a gate (Shazeer, 2020)."""

    def __init__(self, cfg: ModelConfig, out_std: float):
        super().__init__()
        self.cfg = cfg
        self.up = Linear(cfg.d_model, cfg.d_ff, cfg.bias)
        self.gate = Linear(cfg.d_model, cfg.d_ff, cfg.bias) if cfg.activation == "swiglu" else None
        self.down = Linear(cfg.d_ff, cfg.d_model, cfg.bias, std=out_std)

    def forward(self, x: Tensor) -> Tensor:
        match self.cfg.activation:
            case "relu":
                hidden = torch.relu(self.up(x))
            case "gelu":
                hidden = torch.nn.functional.gelu(self.up(x), approximate="tanh")
            case "swiglu":
                assert self.gate is not None
                g = self.gate(x)
                hidden = g * torch.sigmoid(g) * self.up(x)  # SiLU(gate) * up
        return self.down(hidden)


class Block(nn.Module):
    """Attention, then feed-forward, each wrapped in a residual connection and a normalisation."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        out_std = INIT_STD / math.sqrt(2 * cfg.n_layers)  # keeps the residual stream from growing with depth
        self.norm1, self.norm2 = make_norm(cfg), make_norm(cfg)
        self.attn = Attention(cfg, out_std)
        self.ffn = FeedForward(cfg, out_std)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: Tensor, pos: dict[str, Tensor], keep_weights: bool = False) -> Tensor:
        if self.cfg.norm_position == "pre":  # GPT-2 and later: normalise the input of each sub-layer
            x = x + self.drop(self.attn(self.norm1(x), pos, keep_weights))
            return x + self.drop(self.ffn(self.norm2(x)))
        x = self.norm1(x + self.drop(self.attn(x, pos, keep_weights)))  # original Transformer
        return self.norm2(x + self.drop(self.ffn(x)))


# ==== the model =====================================================================================


@dataclass
class TraceStep:
    name: str
    shape: list[int]
    note: str
    rms: float | None = None  # root mean square of the values: shows how the signal grows or shrinks


class Transformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Parameter(torch.empty(cfg.vocab_size, cfg.d_model))
        nn.init.normal_(self.tok_emb, 0.0, INIT_STD)
        self.pos_emb: nn.Parameter | None = None
        if cfg.positional == "learned":
            self.pos_emb = nn.Parameter(torch.empty(cfg.max_seq_len, cfg.d_model))
            nn.init.normal_(self.pos_emb, 0.0, INIT_STD)
        elif cfg.positional == "sinusoidal":
            self.register_buffer("pos_table", sinusoidal_table(cfg.max_seq_len, cfg.d_model), persistent=False)
        elif cfg.positional == "rope":
            cos, sin = rope_tables(cfg.max_seq_len, cfg.head_dim)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)
        else:
            self.register_buffer("alibi", alibi_slopes(cfg.n_heads), persistent=False)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.final_norm = make_norm(cfg) if cfg.norm_position == "pre" else None
        self.head = None if cfg.tie_embeddings else Linear(cfg.d_model, cfg.vocab_size, bias=False)

    def _positions(self) -> dict[str, Tensor]:
        match self.cfg.positional:
            case "rope":
                return {"cos": self.rope_cos, "sin": self.rope_sin}
            case "alibi":
                return {"slopes": self.alibi}
        return {}

    def forward(
        self, ids: Tensor, targets: Tensor | None = None, trace: list[TraceStep] | None = None
    ) -> tuple[Tensor, Tensor | None]:
        """Logits (B, T, V) for the next token at every position, and the loss if targets are given.

        Pass a list as ``trace`` to record what each stage does to one batch (and keep attention weights).
        """
        b, t = ids.shape
        if t > self.cfg.max_seq_len:
            raise ValueError(f"Sequence of {t} tokens is longer than max_seq_len ({self.cfg.max_seq_len}).")

        def rec(name: str, x: Tensor, note: str) -> None:
            if trace is not None:
                rms = float(x.detach().float().pow(2).mean().sqrt()) if x.is_floating_point() else None
                trace.append(TraceStep(name, list(x.shape), note, rms))

        rec("Token ids", ids, "Each text is a row of token ids from the tokenizer.")
        x = self.tok_emb[ids]
        rec("Token embeddings", x,
            "Each id is replaced by its row of the embedding table: a vector of d_model numbers.")
        if self.pos_emb is not None:
            x = x + self.pos_emb[:t]
            rec("+ learned positions", x, "A trainable vector per position is added.")
        elif self.cfg.positional == "sinusoidal":
            x = x + self.pos_table[:t]
            rec("+ sinusoidal positions", x, "A fixed wave pattern per position is added.")
        x = self.drop(x)
        pos = self._positions()
        for i, block in enumerate(self.blocks):
            x = block(x, pos, keep_weights=trace is not None)
            if trace is not None and (i < 2 or i == len(self.blocks) - 1):
                rec(f"Block {i + 1}", x, "Attention mixes information between tokens, the feed-forward network "
                    "transforms each token; both are added to the residual stream." if i == 0 else "Same shape again.")
        if self.final_norm is not None:
            x = self.final_norm(x)
            rec("Final normalisation", x, "Pre-norm models normalise once more before the output layer.")
        weight = self.tok_emb if self.head is None else self.head.weight
        logits = x @ weight.T
        rec("Logits", logits, "One score per vocabulary entry and position: how likely each token comes next.")
        loss = None
        if targets is not None:
            # Targets of -100 are left out (tokens only read, see core/conversation.py). Summing and dividing
            # by the counted targets keeps a window without any at 0 instead of 0 / 0.
            flat = targets.reshape(-1)
            summed = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), flat,
                                                       ignore_index=-100, reduction="sum")
            loss = summed / (flat != -100).sum().clamp(min=1)
        return logits, loss

    @torch.no_grad()
    def generate(self, ids: Tensor, n_new: int, temperature: float = 1.0, generator: torch.Generator | None = None
                 ) -> Tensor:
        """Append n_new tokens, each sampled from the predicted distribution."""
        for _ in range(n_new):
            context = ids[:, -self.cfg.max_seq_len :]
            logits, _ = self(context)
            probs = torch.softmax(logits[:, -1] / max(temperature, 1e-6), dim=-1)
            ids = torch.cat([ids, torch.multinomial(probs, 1, generator=generator)], dim=1)
        return ids


# ==== counting ======================================================================================


def build_on_meta(cfg: ModelConfig) -> Transformer:
    """The model's structure without allocating its weights: for exact parameter counts in live checks."""
    with torch.device("meta"):
        return Transformer(cfg)


def _shape(shape: Any) -> str:
    return " × ".join(f"{x:,}" for x in shape)


def _shapes(modules: list[nn.Module]) -> str:
    """The weights of some modules as "4 × (512 × 512)", identical shapes counted together, in model order."""
    counts: dict[tuple[int, ...], int] = {}
    for m in modules:
        for p in m.parameters():
            counts[tuple(p.shape)] = counts.get(tuple(p.shape), 0) + 1
    return " + ".join(f"{c} × ({_shape(sh)})" if c > 1 else f"({_shape(sh)})" for sh, c in counts.items())


def parameter_groups(model: Transformer) -> list[dict[str, Any]]:
    """Parameters by component, in the order data flows through the model. ``detail`` gives the shapes of the
    weights that make up the count, so every number can be checked by multiplying."""
    cfg = model.cfg

    def n(module_or_param: Any) -> int:
        if isinstance(module_or_param, nn.Parameter):
            return module_or_param.numel()
        return sum(p.numel() for p in module_or_param.parameters())

    per_block = model.blocks[0] if cfg.n_layers else None
    rows = [{"name": "Token embeddings", "detail": f"({_shape(model.tok_emb.shape)}): vocabulary × d_model",
             "params": n(model.tok_emb)}]
    if model.pos_emb is not None:
        rows.append({"name": "Position embeddings",
                     "detail": f"({_shape(model.pos_emb.shape)}): context length × d_model",
                     "params": n(model.pos_emb)})
    if per_block is not None:
        L = cfg.n_layers
        norms = [per_block.norm1, per_block.norm2]
        final = f" + final ({_shape((cfg.d_model,))})" if model.final_norm is not None else ""
        if model.final_norm is not None and isinstance(model.final_norm, LayerNorm):
            final = f" + final 2 × ({_shape((cfg.d_model,))})"
        rows += [
            {"name": "Attention", "detail": f"{L} blocks × [{_shapes([per_block.attn])}]: Q, K, V, output",
             "params": L * n(per_block.attn)},
            {"name": "Feed-forward", "detail": f"{L} blocks × [{_shapes([per_block.ffn])}]: "
             + ("gate, up, down" if cfg.activation == "swiglu" else "up, down"),
             "params": L * n(per_block.ffn)},
            {"name": "Normalisation", "detail": f"{L} blocks × [{_shapes(norms)}]" + final,
             "params": L * (n(per_block.norm1) + n(per_block.norm2))
             + (n(model.final_norm) if model.final_norm is not None else 0)},
        ]
    rows.append({"name": "Output layer",
                 "detail": "shares the token embeddings" if model.head is None
                 else f"({_shape(model.head.weight.shape)}): vocabulary × d_model",
                 "params": 0 if model.head is None else n(model.head)})
    return rows


WEIGHT_ROLES = {
    "tok_emb": "one row of d_model numbers per token; with weight tying also the output layer",
    "pos_emb": "one row of d_model numbers per position, added to the token's row",
    "norm1.weight": "scale of each number after normalising, before attention",
    "norm1.bias": "shift of each number after normalising, before attention",
    "norm2.weight": "scale of each number after normalising, before the feed-forward layer",
    "norm2.bias": "shift of each number after normalising, before the feed-forward layer",
    "attn.q.weight": "query: what each token looks for (d_model → heads × head size)",
    "attn.k.weight": "key: what each token offers (d_model → heads × head size)",
    "attn.v.weight": "value: what each token passes on (d_model → heads × head size)",
    "attn.out.weight": "joins the heads' results (heads × head size → d_model)",
    "ffn.gate.weight": "gate: how much of each hidden number passes (d_model → d_ff)",
    "ffn.up.weight": "widens each token (d_model → d_ff)",
    "ffn.down.weight": "narrows it back (d_ff → d_model)",
    "final_norm.weight": "scale after the last block, before the output",
    "final_norm.bias": "shift after the last block, before the output",
    "head.weight": "one score per vocabulary token (d_model → vocabulary)",
    "head.bias": "a fixed extra score per vocabulary token",
}


def weight_rows(model: Transformer) -> list[dict[str, Any]]:
    """Every weight tensor with its shape and count: the first block stands for all blocks, which have the same
    shapes. The rows add up to the model's parameter count."""
    cfg = model.cfg
    rows: list[dict[str, Any]] = []
    for name, p in model.named_parameters():
        if name.startswith("blocks.") and not name.startswith("blocks.0."):
            continue
        short = name.removeprefix("blocks.0.")
        role = WEIGHT_ROLES.get(short) or ("a fixed extra amount per output number" if short.endswith(".bias")
                                           else "")
        in_block = name.startswith("blocks.0.")
        rows.append({
            "name": f"block.{short}" if in_block else name,
            "shape": f"({_shape(p.shape)})",
            "params": p.numel(),
            "times": cfg.n_layers if in_block else 1,
            "total": p.numel() * (cfg.n_layers if in_block else 1),
            "role": role,
        })
    return rows


def _group_of(name: str) -> str:
    """The part of ``parameter_groups`` a weight (as ``weight_rows`` names it) belongs to."""
    short = name.removeprefix("block.")
    if name == "tok_emb":
        return "Token embeddings"
    if name == "pos_emb":
        return "Position embeddings"
    if short.startswith("attn."):
        return "Attention"
    if short.startswith("ffn."):
        return "Feed-forward"
    if short.startswith(("norm", "final_norm")):
        return "Normalisation"
    return "Output layer"


def _dims(name: str, shape: tuple[int, ...], cfg: ModelConfig) -> list[dict[str, Any]]:
    """Each dimension of a weight with the size it stands for, e.g. 1,408 = d_ff, 512 = 8 heads × 64."""
    short = name.removeprefix("block.")
    heads = f"{cfg.n_heads} heads × {cfg.head_dim}"
    # Equal sizes: the later name wins, so d_model (in almost every weight) comes last.
    known = {cfg.max_seq_len: "context", cfg.d_ff: "d_ff", cfg.vocab_size: "vocabulary", cfg.d_model: "d_model"}
    labels: list[str | None] = [None] * len(shape)
    if short.startswith(("attn.q.", "attn.k.", "attn.v.")):
        labels[0] = heads  # outputs: one slice per head
    elif short == "attn.out.weight":
        labels[1] = heads  # inputs: the heads' results side by side
    elif short.startswith("attn.out."):
        labels[0] = "d_model"
    elif name == "pos_emb":
        labels[0] = "context"
    elif short.startswith(("tok_emb", "head.")) or name == "tok_emb":
        labels[0] = "vocabulary"
    elif short.startswith(("ffn.up.", "ffn.gate.")):
        labels[0] = "d_ff"
    elif short.startswith("ffn.down."):
        labels[0] = "d_model"
        if len(shape) > 1:
            labels[1] = "d_ff"
    return [{"size": n, "label": labels[i] or known.get(n, "")} for i, n in enumerate(shape)]


def parameter_breakdown(model: Transformer) -> list[dict[str, Any]]:
    """``parameter_groups`` with the weights of each part: every matrix and vector with its named dimensions,
    how often it repeats (once per block) and its count. A part's weights add up to the part."""
    cfg = model.cfg
    shapes = {(n.removeprefix("blocks.0.") if n.startswith("blocks.0.") else n): tuple(p.shape)
              for n, p in model.named_parameters()}
    groups = [{**g, "weights": []} for g in parameter_groups(model)]
    by_name = {g["name"]: g for g in groups}
    for r in weight_rows(model):
        short = r["name"].removeprefix("block.")
        by_name[_group_of(r["name"])]["weights"].append(
            {**r, "dims": _dims(r["name"], shapes[short], cfg)})
    return groups


def shape_flow(cfg: ModelConfig) -> list[dict[str, str]]:
    """The shape of the numbers at every stage of one forward pass. B = windows per batch, T = tokens per window
    (up to the context length); both stay letters, so they are not mistaken for the model's own sizes."""
    d, h, dh, f, v = cfg.d_model, cfg.n_heads, cfg.head_dim, cfg.d_ff, cfg.vocab_size
    T, n = "T", cfg.max_seq_len

    def sh(*dims: Any) -> str:
        return "(" + ", ".join(f"{x:,}" if isinstance(x, int) else x for x in dims) + ")"

    rows = [
        {"stage": "Token ids", "shape": sh("B", T), "how": "a batch of windows of token ids"},
        {"stage": "Token embeddings", "shape": sh("B", T, d), "how": f"each id picks its row of ({v:,} × {d})"},
    ]
    if cfg.positional == "learned":
        rows.append({"stage": "+ learned positions", "shape": sh("B", T, d), "how": f"adds row t of ({n} × {d})"})
    elif cfg.positional == "sinusoidal":
        rows.append({"stage": "+ sinusoidal positions", "shape": sh("B", T, d),
                     "how": f"adds row t of a fixed ({n} × {d}) table"})
    pre = cfg.norm_position == "pre"
    block = f"In each of the {cfg.n_layers} blocks"
    rows += [
        {"stage": f"{block}: normalise", "shape": sh("B", T, d),
         "how": "before attention" if pre else "after attention and its residual"},
        {"stage": "Q, K, V", "shape": sh("B", T, d), "how": f"each: x · Wᵀ with W of ({d} × {d})"},
        {"stage": "split into heads", "shape": sh("B", h, T, dh), "how": f"{d} = {h} heads × {dh}; no weights"},
    ]
    if cfg.positional == "rope":
        rows.append({"stage": "rotate Q and K (RoPE)", "shape": sh("B", h, T, dh),
                     "how": f"by position, from fixed tables ({n} positions × {dh // 2})"})
    rows += [
        {"stage": "attention scores", "shape": sh("B", h, T, T),
         "how": f"Q · Kᵀ / √{dh}, future masked" + (", minus a distance penalty (ALiBi)"
                                                     if cfg.positional == "alibi" else "") + ", softmax"},
        {"stage": "weighted values", "shape": sh("B", h, T, dh), "how": "scores · V"},
        {"stage": "join heads, output", "shape": sh("B", T, d), "how": f"{h} × {dh} = {d}, then · Wᵀ ({d} × {d})"},
        {"stage": "add to the input (residual)", "shape": sh("B", T, d), "how": "x + attention"},
        {"stage": "normalise", "shape": sh("B", T, d), "how": "before the feed-forward layer" if pre else
         "after the feed-forward layer and its residual"},
        {"stage": "feed-forward hidden", "shape": sh("B", T, f),
         "how": f"SiLU(x · gateᵀ) ⊙ (x · upᵀ), each ({f:,} × {d})" if cfg.activation == "swiglu"
         else f"{cfg.activation.upper()}(x · upᵀ), up ({f:,} × {d})"},
        {"stage": "feed-forward output", "shape": sh("B", T, d), "how": f"· downᵀ, down ({d} × {f:,})"},
        {"stage": "add to the input (residual)", "shape": sh("B", T, d), "how": "x + feed-forward"},
    ]
    if pre:
        rows.append({"stage": "Final normalisation", "shape": sh("B", T, d), "how": "after the last block"})
    rows.append({"stage": "Scores for the next token (logits)", "shape": sh("B", T, v),
                 "how": f"x · Wᵀ with W = the token embeddings ({v:,} × {d})" if cfg.tie_embeddings
                 else f"x · Wᵀ with the output layer ({v:,} × {d})"})
    return rows


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def training_memory_bytes(n_params: int) -> int:
    """fp32 weights + gradients + two Adam moments = 16 bytes per parameter (activations excluded)."""
    return 16 * n_params
