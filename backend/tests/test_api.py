import threading

import pytest
from fastapi.testclient import TestClient

from heimgeist.api.app import create_app
from heimgeist.core.jobs import JobManager
from heimgeist.core.project import ProjectStore


@pytest.fixture
def client(tmp_path):
    return TestClient(create_app(ProjectStore(tmp_path)))


@pytest.fixture
def pid(client):
    return client.post("/api/projects", json={"name": "Test"}).json()["id"]


def test_steps_expose_schema_with_metadata(client):
    steps = client.get("/api/steps").json()
    assert [s["id"] for s in steps] == ["data", "base", "tokenizer", "embeddings", "architecture", "training"]
    kinds = {s["id"]: s["kinds"] for s in steps}
    assert kinds["base"] == ["finetune"] and kinds["tokenizer"] == ["scratch"] and kinds["training"] is None
    arch = next(s for s in steps if s["id"] == "architecture")
    props = arch["config_schema"]["properties"]
    assert props["n_heads"]["description"]
    assert props["norm"]["default"] == "auto" and props["norm"]["x-advanced"]
    assert all(s["implemented"] for s in steps)


def test_defaults_are_clean_and_have_metrics(client, pid):
    ev = client.get(f"/api/projects/{pid}/steps/architecture").json()
    assert ev["saved"] is False
    # Only the missing tokenizer blocks building; the settings themselves are fine.
    errors = [f for f in ev["findings"] if f["level"] == "error"]
    assert len(errors) == 1 and "Train the tokenizer" in errors[0]["message"] and not errors[0]["params"]
    total = next(m for m in ev["metrics"] if m["key"] == "params_total")["value"]
    assert 4e6 < total < 6e6  # 4 blocks of d_model 256 plus a tied 10k × 256 embedding table


def test_divisibility_error_with_fix(client, pid):
    ev = client.post(f"/api/projects/{pid}/steps/architecture/evaluate",
                     json={"values": {"n_heads": 3}}).json()
    err = next(f for f in ev["findings"] if f["level"] == "error")
    assert err["params"] == ["n_heads"]
    assert err["fix"] == {"n_heads": 4}  # 2 and 4 are equally close; 4 gives 64-dim heads


def test_cross_step_context(client, pid):
    client.put(f"/api/projects/{pid}/steps/embeddings", json={"values": {"d_model": 384}})
    ev = client.get(f"/api/projects/{pid}/steps/architecture").json()
    assert any("384" in f["message"] for f in ev["findings"] if f["level"] == "error") is False
    assert any(m["key"] == "head_dim" and m["value"] == 96 for m in ev["metrics"])


def test_design_choices_are_automatic_and_explained(client, pid):
    ev = client.get(f"/api/projects/{pid}/steps/architecture").json()
    norm = ev["options"]["norm"][0]
    assert (norm["value"], norm["label"], norm["resolved"]) == ("auto", "Automatic (RMSNorm)", None)
    assert norm["why"].startswith("RMSNorm")  # shown behind the field's "?"
    d_ff = ev["options"]["d_ff"][0]
    assert d_ff["label"] == "Automatic (704)" and d_ff["resolved"] == 704  # 8/3 × 256 rounded up to 64 for SwiGLU
    table = next(p for p in ev["guide"] if p["substep"] == "design")["data"]["rows"]
    assert {r["setting"].split(" (")[0] for r in table} >= {"Normalisation", "Activation", "Dropout"}
    assert all(r["why"] for r in table) and not any(r["highlight"] for r in table)

    # An explicit choice wins, and the automatic label still says what Heimgeist would pick.
    ev = client.post(f"/api/projects/{pid}/steps/architecture/evaluate",
                     json={"values": {"norm": "layernorm", "activation": "gelu"}}).json()
    rows = {r["setting"]: r for r in next(p for p in ev["guide"] if p["substep"] == "design")["data"]["rows"]}
    assert rows["Normalisation"]["choice"] == "LayerNorm" and rows["Normalisation"]["highlight"]
    assert rows["Feed-forward size (d_ff)"]["choice"].startswith("1024")  # 4 × d_model for GELU
    assert ev["options"]["norm"][0]["label"] == "Automatic (RMSNorm)"
    emb = client.get(f"/api/projects/{pid}/steps/embeddings").json()
    assert emb["options"]["positional_encoding"][0]["label"] == "Automatic (RoPE (rotary))"


def test_invalid_values_reported_and_not_saved(client, pid):
    ev = client.post(f"/api/projects/{pid}/steps/architecture/evaluate",
                     json={"values": {"n_heads": 0, "dropout": 0.1}}).json()
    assert ev["values"]["dropout"] == 0.1  # valid fields survive
    assert any(f["params"] == ["n_heads"] for f in ev["findings"])
    r = client.put(f"/api/projects/{pid}/steps/architecture", json={"values": {"n_heads": 0}})
    assert r.status_code == 422


def test_save_roundtrip_and_status(client, pid):
    r = client.put(f"/api/projects/{pid}/steps/data", json={"values": {"max_examples": 5000}})
    assert r.status_code == 200 and r.json()["saved"]
    detail = client.get(f"/api/projects/{pid}").json()
    data = next(s for s in detail["steps"] if s["id"] == "data")
    assert data["saved"] and data["errors"] == 0
    assert client.get(f"/api/projects/{pid}/steps/data").json()["values"]["max_examples"] == 5000


def test_old_projects_are_migrated(tmp_path):
    import json

    store = ProjectStore(tmp_path)
    p = store.create("old")
    f = tmp_path / p.id / "project.json"
    data = json.loads(f.read_text())
    data["task"] = {"type": "translation", "source_lang": "en", "target_lang": "de"}
    f.write_text(json.dumps(data))
    assert store.get(p.id).task.type == "text_completion"


def test_tasks_listed(client):
    tasks = client.get("/api/tasks").json()
    assert [t["id"] for t in tasks] == ["text_completion"]


def test_unknown_ids(client, pid):
    assert client.get("/api/projects/nope/steps/data").status_code == 404
    assert client.get("/api/projects/../etc").status_code == 404
    assert client.get(f"/api/projects/{pid}/steps/nope").status_code == 404
    assert client.put(f"/api/projects/{pid}/steps/export", json={"values": {}}).status_code == 404


def test_model_steps_have_parts_and_errors_block_only_the_last_part_involved(client, pid):
    ev = client.post(f"/api/projects/{pid}/steps/embeddings/evaluate",
                     json={"values": {"d_model": 511, "positional_encoding": "sinusoidal"}}).json()
    subs = {s["id"]: s for s in ev["substeps"]}
    assert list(subs) == ["vectors", "positions"]
    assert subs["vectors"]["blocked"] is None and subs["positions"]["errors"] == 1
    arch = client.get(f"/api/projects/{pid}/steps/architecture").json()
    assert [s["id"] for s in arch["substeps"]] == ["size", "design", "build"]


def test_tokenizer_is_locked_until_the_data_is_prepared(client, pid):
    ev = client.get(f"/api/projects/{pid}/steps/tokenizer").json()
    assert [s["id"] for s in ev["substeps"]] == ["normalisation", "algorithm", "train"]
    assert ev["substeps"][0]["blocked"].startswith("Prepare the dataset")


def test_delete_project(tmp_path):
    jobs = JobManager()
    client = TestClient(create_app(ProjectStore(tmp_path / "projects"), jobs=jobs))
    keep, gone = (client.post("/api/projects", json={"name": n}).json()["id"] for n in ("keep", "gone"))

    release = threading.Event()
    job = jobs.start(gone, "data", lambda progress: release.wait(5))
    assert client.delete(f"/api/projects/{gone}").status_code == 409  # not while something is running
    release.set()
    jobs.wait(job.id)

    assert client.delete(f"/api/projects/{gone}").status_code == 204
    assert [p["id"] for p in client.get("/api/projects").json()] == [keep]
    assert not (tmp_path / "projects" / gone).exists()
    assert client.delete(f"/api/projects/{gone}").status_code == 404
    assert client.delete("/api/projects/..").status_code in (404, 405)
