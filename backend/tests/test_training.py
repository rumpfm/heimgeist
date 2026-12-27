import io
import json
import math
import time

import numpy as np
import pytest
import torch
from test_data import app, new_project, upload  # noqa: F401  (app is a fixture)
from test_model import _wait

from heimgeist.core.model.transformer import ModelConfig, Transformer
from heimgeist.core.training import TokenStream, TrainConfig, lr_at, make_stream, train
from heimgeist.steps.training import TrainingConfig, adam_beta2, auto_lr, resolve


def test_lr_schedules():
    cfg = TrainConfig(steps=100, batch_size=1, seq_len=4, learning_rate=1.0, warmup_steps=10, min_lr_ratio=0.1)
    assert lr_at(0, cfg) == pytest.approx(0.1) and lr_at(9, cfg) == pytest.approx(1.0)  # linear warm-up
    assert lr_at(10, cfg) == pytest.approx(1.0) and lr_at(99, cfg) == pytest.approx(0.1, abs=1e-3)  # cosine down
    assert lr_at(55, cfg) == pytest.approx(0.55, abs=0.02)  # halfway between peak and floor
    lin = TrainConfig(**{**cfg.to_json(), "schedule": "linear"})
    assert lr_at(55, lin) == pytest.approx(0.55, abs=0.02)
    const = TrainConfig(**{**cfg.to_json(), "schedule": "constant"})
    assert lr_at(80, const) == 1.0
    to_zero = TrainConfig(**{**cfg.to_json(), "min_lr_ratio": 0.0})  # annealing: down to nothing
    assert lr_at(99, to_zero) < 1e-3 and lr_at(55, to_zero) == pytest.approx(0.5, abs=0.02)


def test_the_lowest_learning_rate_can_be_chosen(app):  # noqa: F811
    client, jobs = app
    pid = _project_with_model(client, jobs)
    _wait(client, jobs, pid, "architecture", {"n_layers": 1, "n_heads": 2})
    base = f"/api/projects/{pid}/steps/training"
    ev = client.get(base).json()
    assert ev["options"]["min_lr_ratio"][0]["label"] == "Automatic (10% of the peak)"
    ev = client.post(f"{base}/evaluate", json={"values": {"min_lr_ratio": 0}}).json()
    assert not [f for f in ev["findings"] if f["level"] == "error"]
    curve = next(p for p in ev["guide"] if p["type"] == "lr_schedule")["data"]
    lrs = [pt["lr"] for pt in curve["points"]]
    assert lrs[-1] < 0.01 * max(lrs)  # the curve shown ends near zero
    bad = client.post(f"{base}/evaluate", json={"values": {"min_lr_ratio": 1.5}}).json()
    assert any("min_lr_ratio" in f["params"] for f in bad["findings"] if f["level"] == "error")
    _wait(client, jobs, pid, "training", {"steps": 12, "batch_size": 4, "device": "cpu", "min_lr_ratio": 0})
    trained = json.loads((client.app.state.projects_root / pid / "artifacts" / "training" / "training.json")
                         .read_text())
    assert trained["train_config"]["min_lr_ratio"] == 0.0
    assert trained["history"]["points"][-1]["lr"] < 0.2 * trained["train_config"]["learning_rate"]


def test_batches_are_shifted_windows():
    s = TokenStream(np.arange(100, dtype=np.int32))
    x, y = s.batch(4, 8, np.random.default_rng(0))
    assert x.shape == (4, 8) and torch.equal(y, x + 1)
    stream = make_stream(["ab", "c"], lambda t: [ord(ch) for ch in t], eos=0)
    assert stream.ids.tolist() == [97, 98, 0, 99, 0]


def test_training_learns_a_repeating_pattern_and_can_stop():
    torch.manual_seed(0)
    pattern = np.tile(np.arange(10, dtype=np.int32), 300)
    stream = TokenStream(pattern)
    model = Transformer(ModelConfig(vocab_size=10, d_model=32, n_layers=1, n_heads=2, d_ff=64, max_seq_len=16))
    cfg = TrainConfig(steps=150, batch_size=8, seq_len=16, learning_rate=3e-3, warmup_steps=10, eval_every=50,
                      eval_batches=2)
    updates = []
    h = train(model, stream, stream, cfg, on_progress=lambda h, m: updates.append(m), sample=lambda m: "x",
              should_stop=lambda: False)
    assert h.steps_done == 150 and h.tokens_seen == 150 * 8 * 16
    assert [e["step"] for e in h.evals] == [0, 50, 100, 150]
    assert h.evals[0]["valid"] > math.log(10) - 0.5 and h.evals[-1]["valid"] < 0.5  # learned the pattern
    assert h.points and updates

    calls = {"n": 0}

    def stop() -> bool:
        calls["n"] += 1
        return calls["n"] > 20

    h = train(model, stream, stream, cfg, on_progress=lambda h, m: None, sample=lambda m: "x", should_stop=stop)
    assert h.stopped_early and h.steps_done == 20 and h.evals[-1]["step"] == 20


def test_automatic_training_settings():
    tc, choices = resolve(TrainingConfig(), d_model=256, seq_len=128)
    assert (tc.optimizer, tc.learning_rate, tc.schedule, tc.warmup_steps, tc.weight_decay, tc.grad_clip) == (
        "adamw", 1e-3, "cosine", 50, 0.1, 1.0)
    assert tc.eval_every == 100 and all(c.auto and c.reason for c in choices)
    assert auto_lr(768, "adamw") == 0.00058 and auto_lr(256, "sgd") == 0.05
    tc, choices = resolve(TrainingConfig(optimizer="adam", learning_rate=2e-3), d_model=256, seq_len=128)
    assert tc.weight_decay == 0.0 and tc.learning_rate == 2e-3
    assert not next(c for c in choices if c.field == "learning_rate").auto


def test_automatic_batches_per_step():
    # One batch per step at any width (Marek et al. 2025); Adam's β2 keeps its memory in tokens instead.
    tc, _ = resolve(TrainingConfig(batch_size=4), d_model=768, seq_len=1024)
    assert tc.accumulation == 1
    tc, _ = resolve(TrainingConfig(batch_size=4, accumulation=3), d_model=768, seq_len=1024)
    assert tc.accumulation == 3
    tc, _ = resolve(TrainingConfig(batch_size=4), d_model=768, seq_len=1024, base={"train_config": {}})
    assert tc.accumulation == 1  # fine-tuning


def test_beta2_follows_the_tokens_per_step():
    assert adam_beta2(524_288) == 0.95  # the reference recipe
    assert adam_beta2(4_000_000) == 0.95  # never below the usual value
    assert 0.95 < adam_beta2(131_072) < 0.99  # 0.95 ** 0.25
    assert adam_beta2(4_096) == 0.999  # small steps: the longest memory allowed
    tc, choices = resolve(TrainingConfig(batch_size=16), d_model=256, seq_len=256)
    assert tc.beta2 == 0.999 and any(c.field == "beta2" for c in choices)


def test_runs_from_a_base_decay_linearly_to_zero():
    base = {"train_config": {"learning_rate": 2e-3, "optimizer": "adamw", "min_lr_ratio": 0.1}}
    tc, _ = resolve(TrainingConfig(), d_model=256, seq_len=256, base=base, phase="sft")
    assert (tc.schedule, tc.min_lr_ratio, tc.learning_rate) == ("linear", 0.0, 2e-4)
    tc, _ = resolve(TrainingConfig(), d_model=256, seq_len=256, base={
        "train_config": {**base["train_config"], "min_lr_ratio": 0.2}}, phase="annealing")
    assert tc.learning_rate == 4e-4  # where the base's run ended
    tc, _ = resolve(TrainingConfig(method="lora"), d_model=256, seq_len=256, base=base, phase="sft")
    assert tc.learning_rate == 2e-3  # LoRA: about 10 × the full fine-tuning rate
    tc, _ = resolve(TrainingConfig(), d_model=256, seq_len=256)
    assert (tc.schedule, tc.min_lr_ratio) == ("cosine", 0.1)  # pre-training leaves the rest to annealing


def _tiny(seed: int = 0) -> Transformer:
    torch.manual_seed(seed)
    return Transformer(ModelConfig(vocab_size=10, d_model=32, n_layers=1, n_heads=2, d_ff=64, max_seq_len=16))


PATTERN = np.tile(np.arange(10, dtype=np.int32), 300)


def _run(model, cfg, **kw):
    stream = TokenStream(PATTERN)  # a stream remembers its position in the text: one per run
    return train(model, stream, stream, cfg, on_progress=lambda h, m: None, sample=lambda m: "x",
                 should_stop=kw.pop("should_stop", lambda: False), **kw)


def test_batches_per_step_add_up_to_one_larger_batch():
    base = dict(steps=10, seq_len=16, learning_rate=3e-3, warmup_steps=0, eval_every=10, eval_batches=1)
    a, b = _tiny(), _tiny()
    ha = _run(a, TrainConfig(batch_size=8, **base))
    hb = _run(b, TrainConfig(batch_size=4, accumulation=2, **base))
    assert ha.tokens_seen == hb.tokens_seen == 10 * 8 * 16
    for pa, pb in zip(a.parameters(), b.parameters(), strict=True):
        assert torch.allclose(pa, pb, atol=1e-5)


def test_stopped_training_continues_from_its_checkpoint():
    cfg = TrainConfig(steps=40, batch_size=4, seq_len=16, learning_rate=3e-3, warmup_steps=5, eval_every=20,
                      eval_batches=1, checkpoint_minutes=60)
    whole = _tiny()
    _run(whole, cfg)

    saved: list[dict] = []
    calls = {"n": 0}

    def stop() -> bool:
        calls["n"] += 1
        return calls["n"] > 15

    first = _tiny()
    h = _run(first, cfg, should_stop=stop, checkpoint=saved.append)
    assert h.stopped_early and h.steps_done == 15 and len(saved) == 1  # saved when stopped
    state = saved[0]
    buf = io.BytesIO()
    torch.save(state, buf)  # the step stores it like this and loads it with weights_only=True
    buf.seek(0)
    loaded = torch.load(buf, weights_only=True)

    second = _tiny(seed=1)  # other starting weights: everything comes from the checkpoint
    h2 = _run(second, cfg, resume=loaded)
    assert h2.steps_done == 40 and h2.resumed_from == 15 and not h2.stopped_early
    assert h2.tokens_seen == 40 * 4 * 16 and h2.seconds >= h.seconds
    assert h2.evals[0]["step"] == 0 and h2.evals[-1]["step"] == 40
    for pw, p2 in zip(whole.parameters(), second.parameters(), strict=True):
        assert torch.allclose(pw, p2, atol=1e-6)


def test_checkpoints_are_handed_out_on_time(monkeypatch):
    import heimgeist.core.training as core

    clock = {"t": 0.0}

    def tick() -> float:
        clock["t"] += 10.0  # every call: 10 s later
        return clock["t"]

    monkeypatch.setattr(core.time, "monotonic", tick)
    saved: list[int] = []
    cfg = TrainConfig(steps=30, batch_size=2, seq_len=16, warmup_steps=0, eval_every=1000, eval_batches=1,
                      checkpoint_minutes=1, eval_minutes=2)
    h = _run(_tiny(), cfg, checkpoint=lambda s: saved.append(s["history"]["steps_done"]))
    assert saved and all(0 < s < 30 for s in saved)
    assert len(h.evals) > 2  # measured by time, not only at the start and the end
    assert h.seconds_per_step > 0 and h.checkpoint_step == saved[-1]


def _project_with_model(client, jobs):
    pid = new_project(client)
    words = ["the", "cat", "sat", "on", "a", "mat", "and", "the", "dog", "ran", "under", "the", "big", "red", "house"]
    lines = [" ".join(words[(i * 7 + j) % len(words)] for j in range(5 + i % 9)) + "." for i in range(400)]
    name = upload(client, pid, "story.jsonl", "\n".join(json.dumps({"text": t}) for t in lines))
    _wait(client, jobs, pid, "data", {"source": "upload", "files": [name]})
    _wait(client, jobs, pid, "tokenizer", {"algorithm": "bpe", "vocab_size": 150})
    client.put(f"/api/projects/{pid}/steps/embeddings", json={"values": {"d_model": 32, "max_seq_len": 32}})
    return pid


def test_training_end_to_end(app):  # noqa: F811
    client, jobs = app
    pid = _project_with_model(client, jobs)
    base = f"/api/projects/{pid}/steps"
    ev = client.get(f"{base}/training").json()
    assert ev["substeps"][0]["blocked"].startswith("Build the model")
    assert client.post(f"{base}/training/run", json={"values": {}}).status_code == 409

    _wait(client, jobs, pid, "architecture", {"n_layers": 1, "n_heads": 2})
    ev = client.get(f"{base}/training").json()
    assert not any(s["blocked"] for s in ev["substeps"])
    assert ev["options"]["optimizer"][0]["label"] == "Automatic (AdamW)"
    # The automatic value fills the field; why it was chosen goes behind the field's "?".
    auto_lr = ev["options"]["learning_rate"][0]
    assert (auto_lr["value"], auto_lr["label"], auto_lr["resolved"]) == (None, "Automatic (0.002)", 0.002)
    assert "model width" in auto_lr["why"] or auto_lr["why"]
    assert ev["options"]["optimizer"][0]["resolved"] is None and ev["options"]["optimizer"][0]["why"]
    assert [p["type"] for p in ev["guide"]] == ["lr_schedule"]
    assert any(m["key"] == "epochs" for m in ev["metrics"])
    # Measured on this computer before training: the time comes first, with how it adds up.
    assert ev["metrics"][0]["key"] == "duration" and "steps ×" in ev["metrics"][0]["formula"]
    assert {"hardware", "memory"} <= {m["key"] for m in ev["metrics"]}

    _wait(client, jobs, pid, "training", {"steps": 60, "batch_size": 8, "device": "cpu"})
    ev = client.get(f"{base}/training").json()
    assert ev["run"]["status"] == "fresh"
    assert [p["type"] for p in ev["report"]] == ["metrics", "loss_curve", "samples"]
    curve = ev["report"][1]["data"]
    assert curve["evals"][-1]["valid"] < curve["evals"][0]["valid"]  # it learned something
    samples = ev["report"][2]["data"]["samples"]
    assert samples[0]["label"] == "Step 60" and samples[-1]["label"] == "Step 0" and samples[0]["continuation"]


def test_stopping_keeps_the_model(app):  # noqa: F811
    client, jobs = app
    pid = _project_with_model(client, jobs)
    _wait(client, jobs, pid, "architecture", {"n_layers": 1, "n_heads": 2})
    r = client.post(f"/api/projects/{pid}/steps/training/run",
                    json={"values": {"steps": 100_000, "batch_size": 4, "device": "cpu"}})
    job_id = r.json()["id"]
    deadline = time.monotonic() + 30
    while not (client.get(f"/api/jobs/{job_id}").json().get("live")) and time.monotonic() < deadline:
        time.sleep(0.05)
    live = client.get(f"/api/jobs/{job_id}").json()["live"]
    assert [p["type"] for p in live] == ["monitor"]
    m = client.get(f"/api/monitor/{pid}").json()  # the monitor reads the running job
    assert m["status"] == "running" and m["job"]["status"] == "running" and m["data"]["steps"] == 100_000
    assert [r["status"] for r in client.get("/api/monitor").json()] == ["running"]
    client.post(f"/api/jobs/{job_id}/cancel")
    job = jobs.wait(job_id, 30)
    assert job.status == "done"
    ev = client.get(f"/api/projects/{pid}/steps/training").json()
    assert ev["run"]["status"] == "fresh" and "Stopped early" in ev["report"][0]["data"]["note"]
    saved = client.get(f"/api/projects/{pid}/versions").json()[0]  # the model kept is saved as a version
    assert saved["kind"] == "stopped" and saved["current"] and saved["label"].startswith("v")

    # the stop left a checkpoint: starting again with the same settings continues from it
    values = {"steps": 100_000, "batch_size": 4, "device": "cpu"}
    notes = [f["message"] for f in ev["findings"]]
    assert any("continues from the checkpoint" in m for m in notes), notes
    r = client.post(f"/api/projects/{pid}/steps/training/run", json={"values": values})
    job_id = r.json()["id"]
    while not (client.get(f"/api/jobs/{job_id}").json().get("live")) and time.monotonic() < deadline + 30:
        time.sleep(0.05)
    client.post(f"/api/jobs/{job_id}/cancel")
    assert jobs.wait(job_id, 30).status == "done"
    ev = client.get(f"/api/projects/{pid}/steps/training").json()
    assert "Continued from the checkpoint at step" in ev["report"][0]["data"]["note"]
    labels = [i["label"] for i in ev["report"][0]["data"]["items"]]
    assert "Training time" in labels

    ev = client.put(f"/api/projects/{pid}/steps/training", json={"values": {**values, "resume": False}}).json()
    assert any("starts over" in f["message"] for f in ev["findings"])
    _wait(client, jobs, pid, "training", {"steps": 5, "batch_size": 4, "device": "cpu"})  # other settings
    ev = client.get(f"/api/projects/{pid}/steps/training").json()
    assert not any("checkpoint" in f["message"] for f in ev["findings"])  # finished: checkpoint deleted


def test_one_pass_reads_every_token():
    stream = TokenStream(np.arange(1003, dtype=np.int32))
    gen = np.random.default_rng(0)
    seen: set[int] = set()
    # one pass: at most len/seq_len + 2 windows
    for _ in range(1003 // 16 + 2):
        x, y = stream.train_batch(1, 16, gen)
        seen |= set(x[0].tolist()) | set(y[0].tolist())
        if len(stream._queue) == 0:
            break
    assert seen == set(range(1003))


@pytest.mark.parametrize("precision", ["bf16", "fp16"])
def test_mixed_precision_trains(precision: str) -> None:
    from heimgeist.core.hardware import supports


    if not supports("cpu", precision):
        pytest.skip(f"{precision} not available on this CPU")
    model = Transformer(ModelConfig(vocab_size=20, d_model=16, n_layers=1, n_heads=2, d_ff=32, max_seq_len=8))
    stream = TokenStream(np.arange(400, dtype=np.int32) % 20)
    cfg = TrainConfig(steps=30, batch_size=4, seq_len=8, learning_rate=1e-2, warmup_steps=0, eval_every=30,
                      eval_batches=2, precision=precision)  # type: ignore[arg-type]
    h = train(model, stream, stream, cfg, on_progress=lambda *_: None, sample=lambda _: "",
              should_stop=lambda: False)
    assert not h.diverged and h.evals[-1]["valid"] < h.evals[0]["valid"]


def test_keep_awake_is_released() -> None:
    from heimgeist.core import hardware

    with hardware.keep_awake(False) as ok:
        assert not ok
    with hardware.keep_awake(True) as ok:
        assert ok == (hardware.keep_awake_method() is not None)


def test_only_available_hardware_is_offered(app, monkeypatch):  # noqa: F811
    import heimgeist.steps.training as training_step

    monkeypatch.setattr(training_step, "available_devices", lambda: ["cpu"])
    client, jobs = app
    pid = _project_with_model(client, jobs)
    ev = client.put(f"/api/projects/{pid}/steps/training", json={"values": {"device": "cuda"}}).json()
    # this computer's hardware, and the cloud GPU, which needs nothing here
    assert [o["value"] for o in ev["options"]["device"]] == ["auto", "cpu", "runpod"]
    # A project that asks for missing hardware is reported, not a crash.
    assert any(f["params"] == ["device"] and f["level"] == "error" for f in ev["findings"])


def test_training_monitor(app, monkeypatch):  # noqa: F811
    import heimgeist.core.training as core_training

    monkeypatch.setattr(core_training, "REPORT_SECONDS", 0.0)  # a reading at every step
    client, jobs = app
    pid = _project_with_model(client, jobs)
    assert client.get("/api/monitor").json() == []  # nothing trained yet
    _wait(client, jobs, pid, "architecture", {"n_layers": 1, "n_heads": 2})
    _wait(client, jobs, pid, "training", {"steps": 40, "batch_size": 8, "device": "cpu"})

    runs = client.get("/api/monitor").json()
    assert [(r["run"], r["status"]) for r in runs] == [(pid, "done")] and r_has(runs[0], "project_name", "when")
    m = client.get(f"/api/monitor/{pid}").json()
    assert m["status"] == "done" and m["job"]["status"] == "done"
    d = m["data"]
    assert d["steps"] == 40 and d["tokens_per_step"] > 0 and d["device_label"] == "CPU" and d["uniform"] > 0
    h = d["history"]
    assert h["steps_done"] == 40 and h["points"] and h["evals"] and h["samples"]
    perf = h["perf"]
    assert perf and all({"t", "step", "tokens_per_s", "rss", "cpu"} <= set(x) for x in perf)
    assert perf[-1]["rss"] > 0 and any(x["tokens_per_s"] for x in perf)
    assert [c["step"] for c in m["checkpoints"]][0] == 40 and m["checkpoints"][0]["size"] > 0
    assert "rss" in m["system"] and m["resume"] is None
    step = next(s for s in client.get("/api/steps").json() if s["id"] == "training")
    assert step["monitored"]
    assert client.get("/api/monitor/nope").status_code == 404


def r_has(row, *keys):
    return all(k in row for k in keys)


def test_thinning_keeps_the_whole_run():
    from heimgeist.core.training import _thin

    perf = [{"t": i} for i in range(10)]
    thinned = _thin(perf)
    assert thinned[0]["t"] == 0 and thinned[-1]["t"] == 9 and len(thinned) == 8


def test_the_monitor_reads_a_run_saved_before_snapshots():
    from heimgeist.steps.training import monitor_data

    old = {"points": [{"step": 1, "train": 3.0, "lr": 0.001, "grad_norm": 1.0}], "evals": [], "samples": [],
           "steps_done": 1, "tokens_seen": 64, "seconds": 1.0}
    h = monitor_data(old, {"steps": 1, "batch_size": 2, "seq_len": 32}, 5.0)["history"]
    assert h["snapshots"] == [] and h["checkpoint_step"] is None and h["points"] == old["points"]
