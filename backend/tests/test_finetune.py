import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
from test_data import app, upload  # noqa: F401  (app is a fixture)
from test_export import export
from test_model import _wait
from test_training import _project_with_model

import heimgeist.core.training as training
from heimgeist.core.model.lora import LoRALinear, apply_lora, freeze_lower, merge_lora
from heimgeist.core.model.transformer import ModelConfig, Transformer
from heimgeist.core.training import TokenStream, TrainConfig, mixed_batch, train


def _tiny(**kw) -> Transformer:
    cfg = ModelConfig(**{"vocab_size": 20, "d_model": 16, "n_layers": 2, "n_heads": 2, "d_ff": 32,
                         "max_seq_len": 16, "positional": "rope", "norm": "rmsnorm", "norm_position": "pre",
                         "activation": "swiglu", "bias": False, "dropout": 0.0, "tie_embeddings": True, **kw})
    torch.manual_seed(0)
    return Transformer(cfg)


def _stream(n=2000, seed=0) -> TokenStream:
    return TokenStream(np.random.default_rng(seed).integers(4, 20, size=n).astype(np.int32))


def test_lora_starts_as_the_base_and_merges_exactly():
    model = _tiny()
    x = torch.randint(0, 20, (2, 10))
    before, _ = model(x)
    trainable = apply_lora(model, rank=4, feed_forward=True)
    after, _ = model(x)
    assert torch.allclose(before, after)  # B starts at zero
    lora = [p for n, p in model.named_parameters() if p.requires_grad]
    assert trainable == sum(p.numel() for p in lora) and all(n.endswith((".a", ".b")) for n, p in
                                                          model.named_parameters() if p.requires_grad)
    _, loss = model(x, torch.randint(0, 20, (2, 10)))
    loss.backward()
    assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
    with torch.no_grad():  # pretend training changed the LoRA matrices
        for m in model.modules():
            if isinstance(m, LoRALinear):
                m.b.normal_(0, 0.1)
    model.eval()
    adapted, _ = model(x)
    merge_lora(model)
    merged, _ = model(x)
    assert not any(isinstance(m, LoRALinear) for m in model.modules())
    assert torch.allclose(adapted, merged, atol=1e-5)
    assert set(model.state_dict()) == set(_tiny().state_dict())  # the plain architecture again


def _cfg(**kw) -> TrainConfig:
    return TrainConfig(**{"steps": 20, "batch_size": 4, "seq_len": 8, "learning_rate": 1e-2, "warmup_steps": 0,
                          "eval_every": 5, "eval_batches": 2, **kw})


def _train(model, cfg, **kw):
    return train(model, _stream(), _stream(seed=1), cfg, on_progress=lambda h, m: None, sample=lambda m: "",
                 should_stop=lambda: False, **kw)


def test_frozen_layers_do_not_change():
    model = _tiny()
    frozen = {n: p.detach().clone() for n, p in model.named_parameters()
              if n.startswith(("tok_emb", "blocks.0."))}
    freeze_lower(model, 1)
    _train(model, _cfg())
    for n, p in model.named_parameters():
        if n in frozen:
            assert torch.equal(p.detach(), frozen[n]), n
    assert not torch.equal(model.blocks[1].attn.q.weight, _tiny().blocks[1].attn.q.weight)


def test_original_text_is_mixed_in():
    gen = np.random.default_rng(0)
    main = TokenStream(np.full(500, 5, dtype=np.int32))
    extra = TokenStream(np.full(500, 9, dtype=np.int32))
    rows = [mixed_batch(main, extra, 0.25, 16, 8, gen)[0] for _ in range(200)]
    share = float(np.mean([(r[:, 0] == 9).float().mean() for r in rows]))
    assert abs(share - 0.25) < 0.03
    assert (mixed_batch(main, None, 0.25, 16, 8, gen)[0] == 5).all()


def test_keep_best_restores_the_best_weights(monkeypatch):
    losses = iter([5.0, 5.0, 3.0, 2.0, 4.0, 4.0, 4.0, 4.5, 4.0, 4.8])  # (train, valid) at steps 0, 5, 10, 15, 20
    monkeypatch.setattr(training, "estimate_loss", lambda *a: next(losses))
    snapshots = {}

    def sample(m):
        snapshots[len(snapshots) * 5] = {k: v.detach().clone() for k, v in m.state_dict().items()}
        return ""

    model = _tiny()
    h = train(model, _stream(), _stream(seed=1), _cfg(keep_best=True), on_progress=lambda h, m: None, sample=sample,
              should_stop=lambda: False)
    assert h.best_step == 5 and h.restored_best
    for k, v in model.state_dict().items():
        assert torch.equal(v, snapshots[5][k])


def _finetune_project(client, jobs, base_pid):
    umbrella = client.get(f"/api/projects/{base_pid}").json()["project"]["umbrella"]
    pid = client.post("/api/projects", json={"name": "tuned", "kind": "finetune", "umbrella": umbrella}).json()["id"]
    a, b, c = ("robot", "bird", "tree", "boat"), ("sat", "ran", "slept", "hid", "sang"), ("red", "big", "old", "wet")
    lines = [f"the {a[i % 4]} {b[i % 5]} on the {c[i % 4]} {a[(i // 4) % 4]} and the {c[(i // 3) % 4]} one "
             f"{b[(i // 7) % 5]}." for i in range(240)]
    name = upload(client, pid, "new.jsonl", "\n".join(json.dumps({"text": t}) for t in lines))
    _wait(client, jobs, pid, "data", {"source": "upload", "files": [name]})
    return pid


@pytest.fixture
def base_project(app):  # noqa: F811
    client, jobs = app
    pid = _project_with_model(client, jobs)
    _wait(client, jobs, pid, "architecture", {"n_layers": 2, "n_heads": 2})
    _wait(client, jobs, pid, "training", {"steps": 40, "batch_size": 8, "device": "cpu"})
    return pid


def test_finetune_project_end_to_end(app, base_project, tmp_path, monkeypatch):  # noqa: F811
    client, jobs = app
    pid = _finetune_project(client, jobs, base_project)
    base = f"/api/projects/{pid}/steps"
    detail = client.get(f"/api/projects/{pid}").json()
    assert [s["id"] for s in detail["steps"]] == ["data", "base", "training"]
    assert client.get(f"{base}/training").json()["substeps"][0]["blocked"].startswith("Take over the base")

    ev = client.get(f"{base}/base").json()
    assert [o["value"] for o in ev["options"]["project"]] == [base_project]
    _wait(client, jobs, pid, "base", {"source": "project", "project": base_project})
    ev = client.get(f"{base}/base").json()
    assert [p["type"] for p in ev["report"]][:3] == ["metrics", "table", "table"]

    # Fine-tuning settings and automatic choices.
    ev = client.get(f"{base}/training").json()
    assert [s["id"] for s in ev["substeps"]] == ["length", "method", "optimisation", "train"]
    assert ev["options"]["method"][0]["label"] == "Automatic (Full fine-tuning)"
    lr = ev["options"]["learning_rate"][0]["label"]
    assert lr == "Automatic (0.0002)"  # a tenth of the base's 0.002
    lora = {"replay_fraction": 0.2, "method": "lora", "lora_rank": 4}
    r = client.post(f"{base}/training/evaluate", json={"values": lora})
    metrics = {m["key"]: m for m in r.json()["metrics"]}
    assert metrics["trainable"]["value"] < 10_000  # attention and feed-forward adapted (the default)
    r = client.post(f"{base}/training/evaluate", json={"values": {**lora, "lora_feed_forward": False}})
    attention_only = {m["key"]: m for m in r.json()["metrics"]}["trainable"]["value"]
    assert attention_only < metrics["trainable"]["value"]
    r = client.post(f"{base}/training/evaluate", json={"values": lora})
    assert r.json()["options"]["learning_rate"][0]["label"] == "Automatic (0.002)"  # LoRA: the base's peak

    _wait(client, jobs, pid, "training", {"steps": 30, "batch_size": 8, "device": "cpu", "method": "lora",
                                         "lora_rank": 4, "replay_fraction": 0.2})
    ev = client.get(f"{base}/training").json()
    curve = next(p for p in ev["report"] if p["type"] == "loss_curve")["data"]
    assert curve["reference"]["label"].startswith("Base model")

    # The checkpoint knows where it started and how much data it had: the project overview draws it from that.
    umbrella = client.get(f"/api/projects/{pid}").json()["project"]["umbrella"]
    runs = {r["id"]: r for r in client.get(f"/api/umbrellas/{umbrella}").json()["runs"]}
    base_version = runs[base_project]["checkpoints"][0]["id"]
    tuned = runs[pid]["checkpoints"][0]
    assert tuned["from"] == {"run": base_project, "version": base_version}
    assert tuned["data"]["available"]["lines"]["train"] > 0 and tuned["data"]["train_tokens"] > 0
    assert tuned["model"]["params"] > 0 and tuned["model"]["training"]["learning_rate"] > 0

    out, _ = export(client, pid, tmp_path, monkeypatch, name="tuned-model")
    zip_path = Path(out["path"])

    # A fine-tuned package can be the base of another fine-tune project, and keeps working without its source.
    pid2 = _finetune_project(client, jobs, base_project)
    upload_name = upload_bytes(client, pid2, "tuned-model.zip", zip_path.read_bytes())
    _wait(client, jobs, pid2, "base", {"source": "package", "package": [upload_name]})
    ev2 = client.get(f"/api/projects/{pid2}/steps/base").json()
    rows = {r["setting"]: r["value"] for r in ev2["report"][1]["data"]["rows"]}
    assert "fine-tuned from" in rows["Taken from"]
    assert any(n["title"] == "Without the base's training text" for n in ev2["report"])
    assert any(f["message"].startswith("The base came from a package") for f in
               client.post(f"/api/projects/{pid2}/steps/training/evaluate",
                           json={"values": {"replay_fraction": 0.3}}).json()["findings"])

    # Deleting the base project does not break the fine-tune project.
    shutil.rmtree(client.app.state.projects_root / base_project)
    assert client.get(f"{base}/base").json()["findings"][0]["message"].startswith("This project no longer")


def upload_bytes(client, pid, name, content: bytes):
    r = client.post(f"/api/projects/{pid}/uploads", files=[("files", (name, content, "application/zip"))])
    assert r.status_code == 201, r.text
    return r.json()[0]["name"]


def test_finetune_this_model_in_one_click(app, base_project):  # noqa: F811
    client, _ = app
    projects = {p["id"]: p for p in client.get("/api/projects").json()}
    assert projects[base_project]["trained"] is True

    untrained = client.post("/api/projects", json={"name": "empty"}).json()["id"]
    assert client.post(f"/api/projects/{untrained}/finetune").status_code == 409

    r = client.post(f"/api/projects/{base_project}/finetune")
    assert r.status_code == 201, r.text
    p = r.json()
    base_name = projects[base_project]["name"]
    assert (p["kind"], p["name"], p["based_on"], p["trained"]) == ("finetune", f"{base_name} fine-tuned", base_name,
                                                                    False)
    assert "trained" not in json.loads((client.app.state.projects_root / p["id"] / "project.json").read_text())
    ev = client.get(f"/api/projects/{p['id']}/steps/base").json()
    assert ev["saved"] and (ev["values"]["source"], ev["values"]["project"]) == ("project", base_project)
    named = client.post(f"/api/projects/{base_project}/finetune", json={"name": "answers"}).json()
    assert named["name"] == "answers"


def test_reset_to_the_base_model(app, base_project):  # noqa: F811
    client, jobs = app
    pid = _finetune_project(client, jobs, base_project)
    _wait(client, jobs, pid, "base", {"source": "project", "project": base_project})
    _wait(client, jobs, pid, "training", {"steps": 6, "batch_size": 4, "device": "cpu"})
    artifacts = client.app.state.projects_root / pid / "artifacts"
    (artifacts / ".checkpoints" / "training").mkdir(parents=True)  # as left by a stopped run

    r = client.delete(f"/api/projects/{pid}/steps/training/output")
    assert r.status_code == 200, r.text
    assert r.json() == ["Training"]
    assert (artifacts / "base" / "model.pt").is_file() and not (artifacts / ".checkpoints" / "training").exists()
    assert client.get(f"/api/projects/{pid}/steps/training").json()["run"]["status"] == "none"
    assert client.get(f"/api/projects/{pid}/steps/training").json()["values"]["steps"] == 6  # settings stay
    assert client.delete(f"/api/projects/{pid}/steps/nope/output").status_code == 404


def test_a_quick_run_keeps_no_epoch_snapshots(monkeypatch):
    """Snapshots only once enough training time has passed: a run of seconds keeps only its result."""
    saved = []
    snap = lambda m, h: saved.append(h.steps_done)  # noqa: E731
    _train(_tiny(), _cfg(), snapshot=snap, snapshot_every=5, snapshot_seconds=300)
    assert saved == []
    _train(_tiny(), _cfg(), snapshot=snap, snapshot_every=5, snapshot_seconds=0)
    assert saved == [5, 10, 15]  # not at the last step: that is the run's own result


def test_a_run_of_a_project_shows_where_it_starts(app, base_project):  # noqa: F811
    client, _ = app
    umbrella = client.get(f"/api/projects/{base_project}").json()["project"]["umbrella"]
    vid = client.get(f"/api/projects/{base_project}/versions").json()[0]["id"]
    planned = client.post(f"/api/umbrellas/{umbrella}/runs",
                          json={"phase": "sft", "start": {"run": base_project}}).json()
    sft = client.post(f"/api/umbrellas/{umbrella}/runs",
                      json={"phase": "annealing", "start": {"run": base_project, "version": vid}}).json()
    ev = client.get(f"/api/projects/{sft['id']}/steps/base").json()
    # Nothing to choose: the start was set when the run was created.
    assert set(ev["hidden"]) == {"source", "project", "version", "package"}
    start = next(p for p in ev["guide"] if p["type"] == "start_from")
    assert start["substep"] == "choose" and ev["substeps"][0]["title"] == "Starts from"
    d = start["data"]
    assert d["run"] == base_project and d["version"] == vid and d["trained"] and d["params"] > 0
    assert d["number"] == 1 and d["valid_loss"] is not None and d["phase_name"]
    # From a run's current model: the version it is now.
    d = next(p for p in client.get(f"/api/projects/{planned['id']}/steps/base").json()["guide"])["data"]
    assert d["current_model"] and d["version"] == vid
    # A fine-tune project made on its own still chooses its base.
    own = client.post("/api/projects", json={"name": "own", "kind": "finetune"}).json()["id"]
    assert client.get(f"/api/projects/{own}/steps/base").json()["hidden"] == []
