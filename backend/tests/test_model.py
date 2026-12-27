import json
import math
from types import SimpleNamespace

import pytest
import torch
from test_data import app, new_project, upload  # noqa: F401  (app is a fixture)

from heimgeist.core.model.design import auto_dropout, resolve, swiglu_ff
from heimgeist.core.model.transformer import (
    LayerNorm,
    ModelConfig,
    RMSNorm,
    Transformer,
    apply_rope,
    build_on_meta,
    count_parameters,
    parameter_groups,
    rope_tables,
)

SMALL = ModelConfig(vocab_size=50, d_model=32, n_layers=2, n_heads=4, d_ff=64, max_seq_len=16)


def test_gpt2_small_has_its_known_parameter_count():
    gpt2 = ModelConfig(vocab_size=50_257, d_model=768, n_layers=12, n_heads=12, d_ff=3072, max_seq_len=1024,
                       positional="learned", norm="layernorm", activation="gelu", bias=True, tie_embeddings=True)
    model = build_on_meta(gpt2)
    assert count_parameters(model) == 124_439_808
    assert sum(g["params"] for g in parameter_groups(model)) == 124_439_808


def test_norms_match_their_definitions():
    x = torch.randn(3, 5, 8)
    torch.testing.assert_close(LayerNorm(8)(x), torch.nn.functional.layer_norm(x, (8,)))
    rms = RMSNorm(8)(x)
    torch.testing.assert_close(rms.pow(2).mean(-1), torch.ones(3, 5), rtol=1e-4, atol=1e-4)


def test_rope_keeps_lengths_and_depends_only_on_distance():
    cos, sin = rope_tables(16, 8)
    q, k = torch.randn(8), torch.randn(8)
    rot = lambda v, p: apply_rope(v[None], cos[p : p + 1], sin[p : p + 1])[0]  # noqa: E731
    torch.testing.assert_close(rot(q, 5).norm(), q.norm())
    torch.testing.assert_close(rot(q, 3) @ rot(k, 1), rot(q, 9) @ rot(k, 7))


@pytest.mark.parametrize("positional", ["sinusoidal", "learned", "rope", "alibi"])
@pytest.mark.parametrize("variant", [
    {"norm": "rmsnorm", "activation": "swiglu"},
    {"norm": "layernorm", "norm_position": "post", "activation": "relu", "bias": True, "tie_embeddings": False},
])
def test_forward_is_causal_and_starts_near_uniform(positional, variant):
    torch.manual_seed(0)
    cfg = ModelConfig(**{**SMALL.to_json(), "positional": positional, **variant})
    model = Transformer(cfg).eval()
    ids = torch.randint(0, cfg.vocab_size, (2, 10))
    with torch.no_grad():
        logits, loss = model(ids, torch.randint(0, cfg.vocab_size, (2, 10)))
        later, _ = model(torch.where(torch.arange(10) == 7, (ids + 1) % cfg.vocab_size, ids))
    assert logits.shape == (2, 10, cfg.vocab_size)
    assert abs(loss.item() - math.log(cfg.vocab_size)) < 0.5  # random weights: close to uniform guessing
    torch.testing.assert_close(later[:, :7], logits[:, :7])  # the future never leaks into the past
    assert not torch.allclose(later[:, 7:], logits[:, 7:])


def test_trace_and_generate():
    model = Transformer(SMALL).eval()
    trace = []
    model(torch.zeros(1, 5, dtype=torch.long), trace=trace)
    assert [t.name for t in trace][:2] == ["Token ids", "Token embeddings"] and trace[-1].shape == [1, 5, 50]
    assert model.blocks[0].attn.last_weights.shape == (1, 4, 5, 5)
    out = model.generate(torch.zeros(1, 3, dtype=torch.long), 20, generator=torch.Generator().manual_seed(1))
    assert out.shape == (1, 23)
    with pytest.raises(ValueError):
        model(torch.zeros(1, 17, dtype=torch.long))


def test_invalid_configs():
    with pytest.raises(ValueError, match="divisible"):
        ModelConfig(**{**SMALL.to_json(), "n_heads": 3})


def _cfgs(**arch):
    a = dict(n_layers=2, n_heads=4, activation="auto", d_ff=None, norm="auto", norm_position="auto", bias="auto",
             dropout=None)
    e = dict(d_model=32, max_seq_len=16, positional_encoding="auto", tie_embeddings="auto")
    for k, v in arch.items():
        (e if k in e else a)[k] = v
    return SimpleNamespace(**a), SimpleNamespace(**e)


def test_design_auto_choices_and_explicit_overrides():
    d = resolve(*_cfgs(), vocab_size=50, train_tokens=None)
    c = d.config
    assert (c.positional, c.norm, c.norm_position, c.activation, c.bias, c.tie_embeddings) == (
        "rope", "rmsnorm", "pre", "swiglu", False, True)
    assert c.d_ff == swiglu_ff(32) == 128 and all(ch.auto and ch.reason for ch in d.choices)
    d = resolve(*_cfgs(norm="layernorm", activation="gelu", bias="on", tie_embeddings="off", dropout=0.3),
                vocab_size=50, train_tokens=None)
    c = d.config
    assert (c.norm, c.activation, c.d_ff, c.bias, c.tie_embeddings, c.dropout) == (
        "layernorm", "gelu", 128, True, False, 0.3)
    assert not d.choice("norm").auto and d.choice("positional_encoding").auto


def test_auto_dropout_follows_tokens_per_parameter():
    assert auto_dropout(1_000, 10_000)[0] == 0.2
    assert auto_dropout(100_000, 10_000)[0] == 0.1
    assert auto_dropout(1_000_000, 10_000)[0] == 0.0
    assert auto_dropout(None, 10_000)[0] == 0.1


# ---- building through the API --------------------------------------------------------------------


def _wait(client, jobs, pid, step, values):
    r = client.post(f"/api/projects/{pid}/steps/{step}/run", json={"values": values})
    assert r.status_code == 202, r.text
    job = jobs.wait(r.json()["id"])
    assert job.status == "done", job.error


def test_build_model_end_to_end(app):  # noqa: F811
    client, jobs = app
    pid = new_project(client)
    words = ["the", "cat", "sat", "on", "a", "mat", "and", "the", "dog", "ran", "under", "the", "big", "red", "house"]
    lines = [" ".join(words[(i * 7 + j) % len(words)] for j in range(5 + i % 9)) + "." for i in range(400)]
    name = upload(client, pid, "story.jsonl", "\n".join(json.dumps({"text": t}) for t in lines))
    base = f"/api/projects/{pid}/steps"

    r = client.post(f"{base}/architecture/run", json={"values": {}})
    assert r.status_code == 409  # nothing to build from yet

    _wait(client, jobs, pid, "data", {"source": "upload", "files": [name]})
    _wait(client, jobs, pid, "tokenizer", {"algorithm": "bpe", "vocab_size": 150})
    client.put(f"{base}/embeddings", json={"values": {"d_model": 64, "max_seq_len": 32}})
    _wait(client, jobs, pid, "architecture", {"n_layers": 2, "n_heads": 2})

    ev = client.get(f"{base}/architecture").json()
    assert ev["run"]["status"] == "fresh"
    assert [p["type"] for p in ev["report"]] == ["metrics", "architecture", "parameters", "table", "table", "samples"]
    assert ev["report"][0]["data"]["note"].startswith("A decoder-only transformer with")
    # The diagram is drawn from the settings, before and after building.
    diagram = next(p for p in ev["guide"] if p["type"] == "architecture")["data"]
    assert diagram["config"]["n_layers"] == 2
    assert diagram["params"]["attention"] > 0 and diagram["params"]["feed_forward"] > 0
    items = {i["label"]: i for i in ev["report"][0]["data"]["items"]}
    metrics = {k: i["value"] for k, i in items.items()}
    uniform = float(items["Loss before training"]["formula"].rsplit("= ", 1)[1])
    assert abs(metrics["Loss before training"] - uniform) < 0.5
    total = next(m for m in ev["metrics"] if m["key"] == "params_total")["value"]
    assert metrics["Learnable parameters"] == total  # the live count is the real one
    assert any(m["key"] == "tokens_per_param" for m in ev["metrics"])
    assert ev["report"][-1]["data"]["samples"][0]["continuation"]
    fit = next(p for p in ev["guide"] if p["title"] == "Size and training text")["data"]
    assert fit["note"].startswith(("Too large", "A good fit", "Could be larger"))
    # A 3-layer model shows 3 layers without being built again.
    ev = client.put(f"{base}/architecture", json={"values": {"n_layers": 3, "n_heads": 2}}).json()
    assert next(p for p in ev["guide"] if p["type"] == "architecture")["data"]["config"]["n_layers"] == 3

    # Changing the embeddings makes the built model out of date.
    client.put(f"{base}/embeddings", json={"values": {"d_model": 96, "max_seq_len": 32}})
    assert client.get(f"{base}/architecture").json()["run"]["status"] == "stale"


@pytest.mark.parametrize("extra", [
    {},
    {"bias": True, "tie_embeddings": False, "norm": "layernorm", "activation": "gelu", "positional": "learned"},
    {"norm_position": "post", "positional": "alibi"},
])
def test_weight_tables_add_up_to_the_parameter_count(extra):
    from heimgeist.core.model.transformer import (
        build_on_meta,
        count_parameters,
        parameter_groups,
        shape_flow,
        weight_rows,
    )

    cfg = ModelConfig(**{"vocab_size": 8000, "d_model": 512, "n_layers": 8, "n_heads": 8, "d_ff": 1408,
                         "max_seq_len": 512, **extra})
    model = build_on_meta(cfg)
    total = count_parameters(model)
    assert sum(r["total"] for r in weight_rows(model)) == total
    assert sum(g["params"] for g in parameter_groups(model)) == total
    assert all(r["role"] for r in weight_rows(model))
    emb = parameter_groups(model)[0]
    assert emb["detail"].startswith("(8,000 × 512)") and emb["params"] == 8000 * 512
    # One table: each part with its weights, which add up to the part; every dimension says what it stands for.
    from heimgeist.core.model.transformer import parameter_breakdown

    parts = parameter_breakdown(model)
    assert [g["name"] for g in parts] == [g["name"] for g in parameter_groups(model)]
    for g in parts:
        assert sum(w["total"] for w in g["weights"]) == g["params"], g["name"]
        for w in g["weights"]:
            sizes = [d["size"] for d in w["dims"]]
            assert w["params"] == __import__("math").prod(sizes) and all(d["label"] for d in w["dims"]), w
    attn = {w["name"]: w["dims"] for w in next(g for g in parts if g["name"] == "Attention")["weights"]}
    assert [d["label"] for d in attn["block.attn.q.weight"]] == ["8 heads × 64", "d_model"]
    assert [d["label"] for d in attn["block.attn.out.weight"]] == ["d_model", "8 heads × 64"]
    flow = shape_flow(cfg)
    assert flow[0]["shape"] == "(B, T)" and flow[-1]["shape"] == "(B, T, 8,000)"
    assert any(r["shape"] == "(B, 8, T, 64)" for r in flow) and any(r["shape"] == "(B, T, 1,408)" for r in flow)
