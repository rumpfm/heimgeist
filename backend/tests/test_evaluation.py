import math

import torch

from heimgeist.core.evaluate import build_stream, filter_probs, score, write
from heimgeist.core.model.transformer import ModelConfig, Transformer


def _tiny(**kw) -> Transformer:
    cfg = ModelConfig(**{"vocab_size": 12, "d_model": 16, "n_layers": 2, "n_heads": 2, "d_ff": 32,
                         "max_seq_len": 16, "positional": "rope", "norm": "rmsnorm", "norm_position": "pre",
                         "activation": "swiglu", "bias": False, "dropout": 0.0, "tie_embeddings": True, **kw})
    torch.manual_seed(0)
    return Transformer(cfg)


def test_strategies_keep_the_right_tokens():
    logits = torch.tensor([3.0, 2.0, 1.0, 0.0, -1.0])
    greedy = filter_probs(logits, "greedy")
    assert greedy.tolist() == [1.0, 0.0, 0.0, 0.0, 0.0]
    top2 = filter_probs(logits, "top_k", top_k=2)
    assert (top2 > 0).sum() == 2 and math.isclose(float(top2.sum()), 1.0, rel_tol=1e-6)
    p = torch.softmax(logits, 0)  # 0.64, 0.24, 0.09, ...
    nucleus = filter_probs(logits, "top_p", top_p=0.8)
    assert (nucleus > 0).tolist() == [True, True, False, False, False]  # 0.64 < 0.8 ≤ 0.64 + 0.24
    assert (filter_probs(logits, "top_p", top_p=0.5) > 0).sum() == 1  # the best token is always kept
    hot = filter_probs(logits, "temperature", temperature=0.5)
    assert float(hot[0]) > float(p[0])  # low temperature sharpens


def test_uniform_model_scores_ln_vocab():
    model = _tiny()
    with torch.no_grad():
        model.tok_emb.zero_()  # tied: every logit is 0, so the model guesses uniformly
    ids, chars, used = build_stream(["abc", "de"], lambda t: [3 + (ord(c) % 9) for c in t], eos=0, max_tokens=100)
    assert ids[0] == 0 and used == 2 and chars == 3 + 1 + 2 + 1
    s = score(model, ids, chars, seq_len=4)
    assert s.tokens == len(ids) - 1
    assert math.isclose(s.loss, math.log(12), rel_tol=1e-5)
    assert math.isclose(s.bits_per_char, s.tokens * math.log2(12) / chars, rel_tol=1e-5)
    assert sum(n for _, n in s.by_position) == s.tokens


def test_writing_records_candidates():
    model = _tiny()
    steps = write(model, [0, 1, 2], 5, "top_k", top_k=3, seed=1)
    assert len(steps) == 5
    for s in steps:
        assert s["kept"] == 3
        chosen = [c for c in s["candidates"] if c["id"] == s["id"]]
        assert chosen and chosen[0]["sampled"] > 0
    assert write(model, [0, 1], 4, "greedy") == write(model, [0, 1], 4, "greedy")


