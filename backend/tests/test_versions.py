import json
import shutil

import pytest
import torch
from test_data import app  # noqa: F401  (app is a fixture)
from test_finetune import _finetune_project, base_project  # noqa: F401  (base_project is a fixture)
from test_model import _wait

from heimgeist.core import versions
from heimgeist.steps import training as training_step
from heimgeist.steps.training import MAX_SNAPSHOTS


@pytest.fixture(autouse=True)
def snapshots_without_waiting(monkeypatch):
    """The test runs take seconds; here every epoch counts, as in a long run."""
    monkeypatch.setattr(training_step, "SNAPSHOT_MINUTES", 0.0)


def _versions(client, pid):
    r = client.get(f"/api/projects/{pid}/versions")
    assert r.status_code == 200, r.text
    return r.json()


def test_every_run_is_saved_with_a_snapshot_per_epoch(app, base_project):  # noqa: F811
    client, jobs = app
    pid = base_project
    root = client.app.state.projects_root / pid
    vs = _versions(client, pid)
    training = json.loads((root / "artifacts" / "training" / "training.json").read_text())
    tokens_per_step = training["train_config"]["batch_size"] * training["train_config"]["seq_len"] \
        * training["train_config"]["accumulation"]
    per_epoch = -(-training["train_tokens"] // tokens_per_step)
    epochs = -(-40 // per_epoch)
    assert epochs > MAX_SNAPSHOTS + 1  # the fixture's run has more epochs than snapshots are kept
    every = -(-(epochs - 1) // MAX_SNAPSHOTS)  # so every few epochs
    steps = [s for s in range(per_epoch * every, 40, per_epoch * every)]
    assert training["history"]["snapshots"] == steps and len(steps) <= MAX_SNAPSHOTS
    assert [v["kind"] for v in vs] == ["final"] + ["epoch"] * len(steps)
    final, first = vs[0], vs[-1]
    assert final["current"] and not first["current"] and final["step"] == 40
    assert (first["epoch"], first["epochs"], first["step"]) == (every, epochs, steps[0])
    assert first["run"] == final["run"] and first["valid_loss"] is not None
    assert first["label"] == f"v1 · epoch {every} of {epochs} (step {steps[0]})"
    # A snapshot holds the model as it was then, with what is needed to use it on its own.
    snap = root / "versions" / first["id"]
    assert (snap / "tokenizer" / "tokenizer.json").is_file()
    listed = [f["path"] for f in client.get(f"/api/projects/{pid}/files").json()]
    assert f"versions/{first['id']}/model.pt" in listed
    assert not any(p.startswith("versions/") and "/tokenizer/" in p for p in listed)  # kept, but not listed
    assert f"versions/{first['id']}/info" in listed and f"versions/{first['id']}/training.json" not in listed
    info = client.get(f"/api/projects/{pid}/versions/{first['id']}/info").json()
    assert info["checkpoint"]["step"] == steps[0] and info["checkpoint"]["kind"] == "epoch"
    assert info["curve"]["steps"] == 40 and info["curve"]["points"][-1]["step"] == 40  # the whole training run
    assert [s["number"] for s in info["siblings"]][-1] == final["number"]
    a = torch.load(snap / "model.pt", weights_only=True)
    b = torch.load(root / "artifacts" / "training" / "model.pt", weights_only=True)
    assert set(a) == set(b) and any(not torch.equal(a[k], b[k]) for k in a)
    assert json.loads((snap / "training.json").read_text())["history"]["steps_done"] == steps[0]

    vs = _versions(client, pid)

    # Training again adds versions (here one per epoch: 3 epochs); the earlier ones stay.
    _wait(client, jobs, pid, "training", {"steps": 3 * per_epoch, "batch_size": 8, "device": "cpu"})
    vs2 = _versions(client, pid)
    assert [v["kind"] for v in vs2[:3]] == ["final", "epoch", "epoch"] and vs2[0]["current"]
    assert [(v["epoch"], v["epochs"]) for v in vs2[1:3]] == [(2, 3), (1, 3)]
    assert [v["id"] for v in vs2[3:]] == [v["id"] for v in vs]


def test_restore_rename_and_delete(app, base_project):  # noqa: F811
    client, jobs = app
    pid = base_project
    root = client.app.state.projects_root / pid
    old = _versions(client, pid)[0]
    _wait(client, jobs, pid, "training", {"steps": 6, "batch_size": 4, "device": "cpu"})

    r = client.post(f"/api/projects/{pid}/versions/{old['id']}/restore")
    assert r.status_code == 200, r.text
    ev = client.get(f"/api/projects/{pid}/steps/training").json()
    assert ev["run"]["status"] == "fresh" and ev["values"]["steps"] == 40  # its settings came back
    now, then = (torch.load(f, weights_only=True) for f in
                 (root / "artifacts" / "training" / "model.pt", root / "versions" / old["id"] / "model.pt"))
    assert all(torch.equal(now[k], then[k]) for k in then)
    vs = _versions(client, pid)
    assert [v["id"] for v in vs if v["current"]] == [old["id"]]

    # An epoch snapshot can be restored too.
    snap = vs[-1]
    assert client.post(f"/api/projects/{pid}/versions/{snap['id']}/restore").status_code == 200
    assert client.get(f"/api/projects/{pid}/steps/training").json()["run"]["status"] == "fresh"

    r = client.patch(f"/api/projects/{pid}/versions/{old['id']}", json={"name": " before SFT "})
    assert r.json()["name"] == "before SFT" and r.json()["label"] == f"v{old['number']} · before SFT"
    assert client.delete(f"/api/projects/{pid}/versions/{old['id']}").status_code == 204
    assert old["id"] not in {v["id"] for v in _versions(client, pid)}
    assert client.post(f"/api/projects/{pid}/versions/{old['id']}/restore").status_code == 404
    assert client.get(f"/api/projects/{pid}/versions/../x").status_code in (404, 405)


def test_discarding_the_model_keeps_its_versions(app, base_project):  # noqa: F811
    client, jobs = app
    pid = base_project
    n = len(_versions(client, pid))
    assert client.delete(f"/api/projects/{pid}/steps/training/output").status_code == 200
    vs = _versions(client, pid)
    assert len(vs) == n and not any(v["current"] for v in vs)
    # The project can still be a base, through its versions.
    tuned = _finetune_project(client, jobs, pid)
    ev = client.get(f"/api/projects/{tuned}/steps/base", params={}).json()
    assert [o["value"] for o in ev["options"]["project"]] == [pid]
    r = client.post(f"/api/projects/{tuned}/steps/base/evaluate", json={"values": {"project": pid}})
    assert any(f["message"].startswith("This project has no current model") for f in r.json()["findings"])


def test_finetune_from_a_version(app, base_project):  # noqa: F811
    client, jobs = app
    vs = _versions(client, base_project)
    snap = vs[-1]
    pid = _finetune_project(client, jobs, base_project)
    ev = client.post(f"/api/projects/{pid}/steps/base/evaluate", json={"values": {"project": base_project}}).json()
    options = ev["options"]["version"]
    assert options[0]["value"] == "" and options[0]["label"] == "Its current model"
    assert [o["value"] for o in options[1:]] == [f"{base_project}:{v['id']}" for v in vs]
    assert options[1]["hint"] == "current" and options[-1]["description"].startswith("epoch ")

    _wait(client, jobs, pid, "base", {"source": "project", "project": base_project,
                                      "version": f"{base_project}:{snap['id']}"})
    root = client.app.state.projects_root
    taken = torch.load(root / pid / "artifacts" / "base" / "model.pt", weights_only=True)
    saved = torch.load(root / base_project / "versions" / snap["id"] / "model.pt", weights_only=True)
    assert all(torch.equal(taken[k], saved[k]) for k in saved)
    info = json.loads((root / pid / "artifacts" / "base" / "base.json").read_text())
    assert info["version"] == snap["id"] and info["name"].endswith(f"v{snap['number']} · {versions.describe(snap)}")

    # A fine-tuned model's versions remember where they came from.
    _wait(client, jobs, pid, "training", {"steps": 4, "batch_size": 4, "device": "cpu"})
    tuned = _versions(client, pid)[0]
    assert tuned["base"] == info["name"] and tuned["lineage"] == [info["name"]]

    # A version of another project is not taken for this project's.
    other = _finetune_project(client, jobs, base_project)
    r = client.post(f"/api/projects/{other}/steps/base/evaluate",
                    json={"values": {"project": pid, "version": f"{base_project}:{snap['id']}"}})
    assert any("another project" in f["message"] for f in r.json()["findings"])

    # In one click, from a version.
    r = client.post(f"/api/projects/{base_project}/finetune", json={"version": snap["id"]})
    assert r.status_code == 201, r.text
    p = r.json()
    assert p["name"].endswith(f"v{snap['number']} fine-tuned")
    base_cfg = client.get(f"/api/projects/{p['id']}/steps/base").json()["values"]
    assert base_cfg["version"] == f"{base_project}:{snap['id']}"
    assert client.post(f"/api/projects/{base_project}/finetune", json={"version": "9999"}).status_code == 404


def test_a_model_trained_before_versions_is_adopted(app, base_project):  # noqa: F811
    client, jobs = app
    root = client.app.state.projects_root / base_project
    shutil.rmtree(root / "versions")
    (root / "artifacts" / "training" / "version.json").unlink()
    vs = _versions(client, base_project)
    assert len(vs) == 1 and vs[0]["current"] and vs[0]["kind"] == "final" and vs[0]["step"] == 40
    assert vs[0]["trained_at"] == json.loads((root / "artifacts" / "training" / "meta.json").read_text())["finished_at"]
    assert len(_versions(client, base_project)) == 1  # only once


def test_disk_use_is_reported_and_deleting_frees_it(app, base_project):  # noqa: F811
    client, jobs = app
    pid = base_project
    root = client.app.state.projects_root / pid
    uid = next(p for p in client.get("/api/projects").json() if p["id"] == pid)["umbrella"]
    run = next(r for r in client.get(f"/api/umbrellas/{uid}").json()["runs"] if r["id"] == pid)
    use = run["storage"]
    ck = run["checkpoints"][-1]
    assert ck["size"] >= (root / "versions" / ck["id"] / "model.pt").stat().st_size > 0
    assert use["checkpoints"] == sum(c["size"] for c in run["checkpoints"])
    assert use["total"] == use["checkpoints"] + use["uploads"] + use["steps"] + use["other"]
    summary = next(s for s in client.get("/api/umbrellas").json() if s["umbrella"]["id"] == uid)
    assert summary["storage"] >= use["total"]
    tok = run["tokenizer"]
    assert tok["algorithm"] and tok["vocab_size"] > 0 and tok["chars_per_token"] > 0

    # Not while the run trains: a snapshot may be on its way.
    jobs.busy = lambda run_id: run_id == pid
    assert client.delete(f"/api/projects/{pid}/versions/{ck['id']}").status_code == 409
    del jobs.busy
    assert client.delete(f"/api/projects/{pid}/versions/{ck['id']}").status_code == 204
    after = next(s for s in client.get("/api/umbrellas").json() if s["umbrella"]["id"] == uid)
    assert after["storage"] == summary["storage"] - ck["size"]


def test_a_version_set_back_by_keep_the_best_says_which_step_it_holds(app, base_project):  # noqa: F811
    client, _ = app
    pid = base_project
    root = client.app.state.projects_root / pid
    final = _versions(client, pid)[0]
    assert final["kind"] == "final" and "kept_step" in final  # saved with it: here None or an earlier step
    # A version saved before kept_step existed, whose weights Keep the best set back to the first measurement.
    d = root / "versions" / final["id"]
    log = json.loads((d / "training.json").read_text())
    first = log["history"]["evals"][0]
    log["history"].update(best_step=first["step"], restored_best=True)
    (d / "training.json").write_text(json.dumps(log))
    info = json.loads((d / "version.json").read_text())
    info.pop("kept_step", None)
    (d / "version.json").write_text(json.dumps(info))
    v = next(x for x in _versions(client, pid) if x["id"] == final["id"])
    assert v["kept_step"] == first["step"] and v["valid_loss"] == first["valid"] and v["step"] == final["step"]
    assert v["label"].endswith(f"finished, {final['step']:,} steps · kept step {first['step']:,}")
    assert json.loads((d / "version.json").read_text())["kept_step"] == first["step"]  # noted once, kept


def test_the_current_model_is_inspected_with_its_own_config(app, base_project):  # noqa: F811
    client, _ = app
    pid = base_project
    root = client.app.state.projects_root / pid
    # The run's built architecture changed since (as if built again wider): the current model keeps its own.
    model_json = root / "artifacts" / "architecture" / "model.json"
    d = json.loads(model_json.read_text())
    d["config"] = {**d["config"], "d_model": d["config"]["d_model"] * 2}
    model_json.write_text(json.dumps(d))
    from heimgeist.core import inspector
    own = json.loads((root / "versions" / versions.current_id(root) / "training.json").read_text())["model_config"]
    assert inspector._config_near(root, "artifacts/training/model.pt")["d_model"] == own["d_model"]

