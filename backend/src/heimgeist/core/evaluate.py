"""Measuring a trained model and looking inside it: scores, decoding, attention and embeddings."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any, Literal

import torch
from torch import Tensor

from heimgeist.core.conversation import encode_record, is_conversation, learned_chars
from heimgeist.core.model.transformer import Transformer
from heimgeist.core.tokenizers.model import EOS, Tokenizer

Strategy = Literal["greedy", "temperature", "top_k", "top_p"]
LN2 = math.log(2)


# ==== scoring =======================================================================================


@dataclass
class Scores:
    """Loss of the model on a token stream, with breakdowns by position and by token."""

    nats: float = 0.0  # summed loss (natural log)
    tokens: int = 0
    chars: int = 0
    by_position: list[list[float]] = field(default_factory=list)  # [summed loss, count] per position in context
    by_token: dict[int, list[float]] = field(default_factory=dict)  # target id -> [summed loss, count]

    @property
    def loss(self) -> float:
        return self.nats / max(1, self.tokens)

    @property
    def bits_per_char(self) -> float:
        return self.nats / LN2 / max(1, self.chars)


def build_stream(texts: list[str], encode: Callable[[str], list[int]], eos: int, max_tokens: int
                 ) -> tuple[list[int], int, int]:
    """End-of-text first (the model always saw one before a text starts), then texts separated by it.

    Returns the ids, the number of characters they cover (one per text for its end) and the texts used.
    """
    ids, chars, used = [eos], 0, 0
    for t in texts:
        if len(ids) > max_tokens and used:
            break
        ids.extend(encode(t))
        ids.append(eos)
        chars += len(t) + 1
        used += 1
    return ids, chars, used


def build_record_stream(records: list[dict[str, Any]], tok: Tokenizer, max_tokens: int
                        ) -> tuple[list[int], list[int], int, int]:
    """As ``build_stream``, for records that may be conversations: also returns the mask of the tokens that are
    scored (see core/conversation.py). The characters count only what is scored: the answers of conversations."""
    eos = tok.ids[EOS]
    ids, mask, chars, used = [eos], [0], 0, 0
    for r in records:
        if len(ids) > max_tokens and used:
            break
        rec_ids, rec_mask = encode_record(tok, r)
        ids.extend(rec_ids)
        mask.extend(rec_mask)
        ids.append(eos)
        mask.append(0 if is_conversation(r) else 1)  # as in the token files used for training
        chars += learned_chars(r) + 1
        used += 1
    return ids, mask, chars, used


@torch.no_grad()
def score(model: Transformer, ids: list[int], chars: int, seq_len: int, batch_size: int = 16,
          mask: list[int] | None = None) -> Scores:
    """Cut the stream into windows of seq_len predictions and score every next token once. With a ``mask``, only
    the tokens marked 1 are scored (the others are still read)."""
    model.eval()
    s = Scores(chars=chars, by_position=[[0.0, 0] for _ in range(seq_len)])
    starts = [i for i in range(0, len(ids) - 1, seq_len) if len(ids) - i >= 2]
    full = [i for i in starts if i + seq_len + 1 <= len(ids)]
    rest = [i for i in starts if i + seq_len + 1 > len(ids)]
    batches = [full[i : i + batch_size] for i in range(0, len(full), batch_size)] + [[i] for i in rest]
    for batch in batches:
        windows = [ids[i : i + seq_len + 1] for i in batch]
        x = torch.tensor([w[:-1] for w in windows])
        y = torch.tensor([w[1:] for w in windows])
        counted = torch.ones_like(y, dtype=torch.bool) if mask is None else \
            torch.tensor([mask[i + 1 : i + len(w)] for i, w in zip(batch, windows, strict=True)]).bool()
        logits, _ = model(x)
        loss = torch.nn.functional.cross_entropy(logits.transpose(1, 2), y, reduction="none")  # (B, T)
        loss = loss * counted
        s.nats += float(loss.sum())
        s.tokens += int(counted.sum())
        for j, (v, n) in enumerate(zip(loss.sum(0).tolist(), counted.sum(0).tolist(), strict=True)):
            s.by_position[j][0] += v
            s.by_position[j][1] += n
        keep = counted.flatten()
        for t, v in zip(y.flatten()[keep].tolist(), loss.flatten()[keep].tolist(), strict=True):
            acc = s.by_token.setdefault(t, [0.0, 0])
            acc[0] += v
            acc[1] += 1
    # Positions follow each other up to the first that was never scored (short text, or masked everywhere).
    s.by_position = s.by_position[: next((j for j, p in enumerate(s.by_position) if not p[1]), seq_len)]
    return s


# ==== decoding ======================================================================================


def filter_probs(logits: Tensor, strategy: Strategy, temperature: float = 1.0, top_k: int = 40,
                 top_p: float = 0.9) -> Tensor:
    """The distribution a strategy samples from: tokens it rules out get probability 0."""
    if strategy == "greedy":
        out = torch.zeros_like(logits)
        out[int(logits.argmax())] = 1.0
        return out
    probs = torch.softmax(logits / max(temperature, 1e-6), dim=-1)
    if strategy == "top_k":
        k = max(1, min(top_k, probs.numel()))
        keep = torch.zeros_like(probs, dtype=torch.bool)
        keep[torch.topk(probs, k).indices] = True
        probs = probs * keep
    elif strategy == "top_p":
        sorted_p, order = torch.sort(probs, descending=True)
        before = torch.cumsum(sorted_p, 0) - sorted_p  # probability of the tokens ranked above
        keep_sorted = before < top_p  # the smallest set whose total reaches top_p (always the best token)
        keep = torch.zeros_like(probs, dtype=torch.bool)
        keep[order[keep_sorted]] = True
        probs = probs * keep
    return probs / probs.sum()


@torch.no_grad()
def write(model: Transformer, prompt: list[int], n_new: int, strategy: Strategy, *, temperature: float = 1.0,
          top_k: int = 40, top_p: float = 0.9, seed: int = 0, candidates: int = 8, stop_id: int | None = None
          ) -> list[dict[str, Any]]:
    """Generate token by token and record, for each step, the candidates and what the strategy kept."""
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    ids = list(prompt)
    steps = []
    for _ in range(n_new):
        logits, _ = model(torch.tensor([ids[-model.cfg.max_seq_len :]]))
        last = logits[0, -1]
        raw = torch.softmax(last, dim=-1)
        kept = filter_probs(last, strategy, temperature, top_k, top_p)
        nxt = int(torch.multinomial(kept, 1, generator=gen)) if strategy != "greedy" else int(kept.argmax())
        best = torch.topk(raw, min(candidates, raw.numel())).indices.tolist()
        if nxt not in best:
            best = [*best[:-1], nxt]
        steps.append({
            "id": nxt,
            "candidates": [{"id": i, "prob": float(raw[i]), "sampled": float(kept[i])} for i in best],
            "kept": int((kept > 0).sum()),
        })
        ids.append(nxt)
        if stop_id is not None and nxt == stop_id:
            break
    return steps


def filter_probs_batch(logits: Tensor, strategy: Strategy, temperature: float = 1.0, top_k: int = 40,
                       top_p: float = 0.9) -> Tensor:
    """``filter_probs`` for a batch: one distribution per row of (B, V) logits."""
    if strategy == "greedy":
        out = torch.zeros_like(logits)
        out.scatter_(1, logits.argmax(1, keepdim=True), 1.0)
        return out
    probs = torch.softmax(logits / max(temperature, 1e-6), dim=-1)
    if strategy == "top_k":
        k = max(1, min(top_k, probs.shape[1]))
        cut = torch.topk(probs, k, dim=1).values[:, -1:]
        probs = torch.where(probs >= cut, probs, torch.zeros_like(probs))
    elif strategy == "top_p":
        sorted_p, order = torch.sort(probs, dim=1, descending=True)
        keep_sorted = (torch.cumsum(sorted_p, 1) - sorted_p) < top_p
        keep = torch.zeros_like(probs, dtype=torch.bool).scatter_(1, order, keep_sorted)
        probs = probs * keep
    return probs / probs.sum(1, keepdim=True)


@torch.no_grad()
def write_batch(model: Transformer, prompts: list[list[int]], n_new: int, strategy: Strategy, *,
                temperature: float = 1.0, top_k: int = 40, top_p: float = 0.9, seed: int = 0,
                stop_id: int | None = None) -> list[list[int]]:
    """Continue prompts of equal length together; each continuation ends before ``stop_id``."""
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    ids = torch.tensor(prompts)
    for _ in range(n_new):
        logits, _ = model(ids[:, -model.cfg.max_seq_len :])
        kept = filter_probs_batch(logits[:, -1], strategy, temperature, top_k, top_p)
        nxt = kept.argmax(1) if strategy == "greedy" else torch.multinomial(kept, 1, generator=gen)[:, 0]
        ids = torch.cat([ids, nxt[:, None]], dim=1)
    out = []
    for row in ids[:, len(prompts[0]) :].tolist():
        out.append(row[: row.index(stop_id)] if stop_id is not None and stop_id in row else row)
    return out


# ==== attention =====================================================================================


# ==== embeddings ====================================================================================


@torch.no_grad()
def stream_tokens(model: Transformer, prompt: list[int], n_new: int, strategy: Strategy, *, temperature: float = 1.0,
                  top_k: int = 40, top_p: float = 0.9, seed: int | None = None, stop_id: int | None = None
                  ) -> Iterator[int]:
    """Yield new token ids one at a time, so a caller can show them as they come."""
    model.eval()
    gen = torch.Generator()
    if seed is None:
        gen.seed()
    else:
        gen.manual_seed(seed)
    ids = list(prompt)
    for _ in range(n_new):
        logits, _ = model(torch.tensor([ids[-model.cfg.max_seq_len :]]))
        kept = filter_probs(logits[0, -1], strategy, temperature, top_k, top_p)
        nxt = int(kept.argmax()) if strategy == "greedy" else int(torch.multinomial(kept, 1, generator=gen))
        if stop_id is not None and nxt == stop_id:
            return
        ids.append(nxt)
        yield nxt
