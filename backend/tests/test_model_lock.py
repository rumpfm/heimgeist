"""The model settings of a project are fixed after its first training; another model starts a new project."""

import os

from test_data import app  # noqa: F401  (app is a fixture)
from test_finetune import base_project  # noqa: F401  (base_project is a fixture)
from test_model import _wait


def _step(client, pid, sid):
    r = client.get(f"/api/projects/{pid}/steps/{sid}")
    assert r.status_code == 200, r.text
    return r.json()


def test_the_model_settings_are_locked_after_the_first_training(app, base_project):  # noqa: F811
    client, _ = app
    pid = base_project
    arch = _step(client, pid, "architecture")
    assert {"n_layers", "n_heads", "d_ff"} <= set(arch["locked"]) and "dropout" not in arch["locked"]
    assert "d_model" in _step(client, pid, "embeddings")["locked"]
    assert arch["values"]["n_layers"] == 2

    # A change to the model is refused, on every way in; a setting that leaves the model as it is stays free.
    values = arch["values"]
    r = client.put(f"/api/projects/{pid}/steps/architecture", json={"values": {**values, "n_layers": 3}})
    assert r.status_code == 409 and "new project" in r.json()["detail"]
    r = client.post(f"/api/projects/{pid}/steps/architecture/evaluate",
                    json={"values": {**values, "n_layers": 3}, "save": True})
    assert r.status_code == 409
    r = client.post(f"/api/projects/{pid}/steps/architecture/run", json={"values": {**values, "n_layers": 3}})
    assert r.status_code == 409
    assert client.put(f"/api/projects/{pid}/steps/architecture",
                      json={"values": {**values, "dropout": 0.2}}).status_code == 200

    # The trained tokenizer is part of the model: it is not trained again or removed.
    tok = _step(client, pid, "tokenizer")
    assert tok["run_locked"] and tok["run"]["status"] == "fresh"
    assert client.post(f"/api/projects/{pid}/steps/tokenizer/run", json={"values": tok["values"]}).status_code == 409
    assert client.delete(f"/api/projects/{pid}/steps/tokenizer/output").status_code == 409
    removed = client.delete(f"/api/projects/{pid}/steps/data/output").json()
    assert "Tokenizer" not in removed and _step(client, pid, "tokenizer")["run"]["status"] == "fresh"


def test_another_pretraining_run_of_the_project_gets_its_model(app, base_project):  # noqa: F811
    client, _ = app
    umbrella = client.get(f"/api/projects/{base_project}").json()["project"]["umbrella"]
    r = client.post(f"/api/umbrellas/{umbrella}/runs", json={"phase": "pretraining"})
    assert r.status_code == 201, r.text
    run = r.json()["id"]
    assert _step(client, run, "architecture")["values"]["n_layers"] == 2
    assert "n_layers" in _step(client, run, "architecture")["locked"]
    tok = _step(client, run, "tokenizer")
    assert tok["run"]["status"] == "fresh" and tok["run_locked"]  # the project's tokenizer, taken over


def test_a_new_model_starts_a_new_project_with_the_settings_and_files(app, base_project):  # noqa: F811
    client, jobs = app
    pid = base_project
    before = {sid: _step(client, pid, sid)["values"] for sid in ("data", "tokenizer", "embeddings", "training")}
    r = client.post(f"/api/projects/{pid}/fork",
                    json={"name": "Wider", "step": "architecture", "values": {"n_layers": 3}})
    assert r.status_code == 201, r.text
    new = r.json()
    assert new["umbrella"] != client.get(f"/api/projects/{pid}").json()["project"]["umbrella"]
    arch = _step(client, new["id"], "architecture")
    assert arch["values"]["n_layers"] == 3 and arch["locked"] == {}  # nothing trained there yet: all free
    for sid, values in before.items():
        assert _step(client, new["id"], sid)["values"] == values
    # The uploaded files are shared, not copied.
    root = client.app.state.projects_root
    old_files = sorted(p for p in (root / pid / "uploads").rglob("*") if p.is_file())
    assert old_files
    for f in old_files:
        g = root / new["id"] / "uploads" / f.relative_to(root / pid / "uploads")
        assert os.stat(f).st_ino == os.stat(g).st_ino
    # It builds and trains on its own.
    _wait(client, jobs, new["id"], "data", before["data"])
    _wait(client, jobs, new["id"], "tokenizer", before["tokenizer"])
    _wait(client, jobs, new["id"], "architecture", arch["values"])
