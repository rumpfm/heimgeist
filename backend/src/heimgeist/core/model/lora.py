"""LoRA: fine-tune a big weight matrix through a small trainable correction (Hu et al., 2021).

Instead of changing W (d_out × d_in), training learns two thin matrices B (d_out × r) and A (r × d_in) and
the layer computes x Wᵀ + (alpha / r) · x Aᵀ Bᵀ. W stays frozen. B starts at zero, so at the start the model
behaves exactly like the base. After training, B·A is added into W ("merged"): the result is an ordinary
model with the base architecture and no extra cost.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from heimgeist.core.model.transformer import Linear, Transformer

ATTENTION = ("q", "k", "v", "out")
FEED_FORWARD = ("up", "gate", "down")


class LoRALinear(nn.Module):
    def __init__(self, base: Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base
        for p in base.parameters():
            p.requires_grad_(False)
        d_out, d_in = base.weight.shape
        self.a = nn.Parameter(torch.empty(rank, d_in, device=base.weight.device))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))  # random directions in, as in the LoRA paper
        self.b = nn.Parameter(torch.zeros(d_out, rank, device=base.weight.device))  # zero: starts as the base
        self.scale = alpha / rank

    def forward(self, x: Tensor) -> Tensor:
        return self.base(x) + (x @ self.a.T @ self.b.T) * self.scale

    def merge(self) -> Linear:
        with torch.no_grad():
            self.base.weight += (self.b @ self.a) * self.scale
        for p in self.base.parameters():
            p.requires_grad_(True)
        return self.base


def _targets(model: Transformer, feed_forward: bool) -> list[tuple[nn.Module, str]]:
    out = []
    for block in model.blocks:
        out += [(block.attn, name) for name in ATTENTION]
        if feed_forward:
            out += [(block.ffn, name) for name in FEED_FORWARD if getattr(block.ffn, name) is not None]
    return out


def apply_lora(model: Transformer, rank: int, alpha: float | None = None, feed_forward: bool = False) -> int:
    """Freeze the model and wrap the chosen layers; returns the number of trainable parameters."""
    for p in model.parameters():
        p.requires_grad_(False)
    alpha = float(alpha if alpha is not None else 2 * rank)
    for module, name in _targets(model, feed_forward):
        setattr(module, name, LoRALinear(getattr(module, name), rank, alpha))
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def merge_lora(model: Transformer) -> None:
    """Fold every LoRA correction into its weight and unfreeze the model: back to the plain architecture."""
    for block in model.blocks:
        for module, names in ((block.attn, ATTENTION), (block.ffn, FEED_FORWARD)):
            for name in names:
                layer = getattr(module, name, None)
                if isinstance(layer, LoRALinear):
                    setattr(module, name, layer.merge())
    for p in model.parameters():
        p.requires_grad_(True)


def freeze_lower(model: Transformer, n_layers: int) -> int:
    """Keep the embeddings and the lowest n blocks fixed; returns the number of trainable parameters.

    With weight tying the output layer is the token embedding, so it stays fixed too.
    """
    model.tok_emb.requires_grad_(False)
    if model.pos_emb is not None:
        model.pos_emb.requires_grad_(False)
    for block in model.blocks[:n_layers]:
        for p in block.parameters():
            p.requires_grad_(False)
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
