"""Projects (umbrellas) with runs in three phases, and the checkpoint graph."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from heimgeist.api.app import create_app
from heimgeist.core.lineage import graph, group_runs
from heimgeist.core.project import ProjectStore


def _version(store: ProjectStore, run_id: str, number: int, trained_at: str, **info) -> str:
    vid = f"{number:04d}"
    d = store.root / run_id / "versions" / vid
    d.mkdir(parents=True)
    (d / "version.json").write_text(json.dumps({
        "id": vid, "number": number, "name": "", "created_at": trained_at, "trained_at": trained_at,
        "kind": "final", "step": 100, "steps": 100, "results": {}, **info}))
    (d / "training.json").write_text(json.dumps({
        "model_config": {"vocab_size": 64, "d_model": 32, "n_layers": 1, "n_heads": 2, "d_ff": 64, "max_seq_len": 16},
        "train_config": {}, "history": {"evals": [], "tokens_seen": 0}}))
    return vid


def _base(store: ProjectStore, run_id: str, base_run: str, version: str | None, taken_at: str) -> None:
    d = store.root / run_id / "artifacts" / "base"
    d.mkdir(parents=True)
    (d / "base.json").write_text(json.dumps({"source": "project", "project_id": base_run, "version": version,
                                             "name": "x"}))
    (d / "meta.json").write_text(json.dumps({"finished_at": taken_at}))


def _shape(store: ProjectStore, run_id: str, shape: str) -> None:
    (store.root / run_id / "steps" / "data.json").write_text(json.dumps({"shape": shape}))


def test_runs_from_before_join_the_project_of_their_base(tmp_path):
    store = ProjectStore(tmp_path)
    pre = store.create("Tiny")
    _version(store, pre.id, 1, "2026-01-01T00:00:00")
    _version(store, pre.id, 2, "2026-01-03T00:00:00")
    anneal = store.create("Tiny fine-tuned", kind="finetune")
    _base(store, anneal.id, pre.id, None, "2026-01-02T00:00:00")  # the current model then: v1
    _shape(store, anneal.id, "texts")
    _version(store, anneal.id, 1, "2026-01-04T00:00:00")
    sft = store.create("Tiny chat", kind="finetune")
    _base(store, sft.id, anneal.id, "0001", "2026-01-05T00:00:00")
    _shape(store, sft.id, "conversations")
    other = store.create("Other")

    group_runs(store)
    group_runs(store)  # nothing changes a second time

    umbrellas = {u.name: u for u in store.umbrellas()}
    assert set(umbrellas) == {"Tiny", "Other"}
    tiny = umbrellas["Tiny"].id
    assert {r.id: r.phase for r in store.runs(tiny)} == {pre.id: "pretraining", anneal.id: "annealing",
                                                         sft.id: "sft"}
    assert store.get(other.id).phase == "pretraining" and store.get(other.id).umbrella == umbrellas["Other"].id

    runs = {r["id"]: r for r in graph(store, tiny)}
    assert runs[anneal.id]["start"] == {"run": pre.id, "version": "0001"}
    assert runs[sft.id]["start"] == {"run": anneal.id, "version": "0001"}
    assert [c["number"] for c in runs[pre.id]["checkpoints"]] == [2, 1]
    assert runs[anneal.id]["checkpoints"][0]["from"] == {"run": pre.id, "version": "0001"}


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    return TestClient(create_app(ProjectStore(tmp_path)))


def test_a_project_holds_runs_of_three_phases(client, tmp_path):
    u = client.post("/api/umbrellas", json={"name": "Pygeist", "goal": "A small Python chat model"}).json()
    assert u["goal"] == "A small Python chat model"
    pre = client.post(f"/api/umbrellas/{u['id']}/runs", json={"phase": "pretraining"}).json()
    assert pre["name"] == "Pre-training 1" and pre["kind"] == "scratch" and pre["umbrella"] == u["id"]

    # A run can be planned on one not trained yet: it waits for that run's model.
    planned = client.post(f"/api/umbrellas/{u['id']}/runs", json={"phase": "sft", "start": {"run": pre["id"]}}).json()
    finding = client.get(f"/api/projects/{planned['id']}/steps/base").json()["findings"]
    assert any("starts from the model of “Pre-training 1”, which is not trained yet" in f["message"] for f in finding)
    runs = {r["id"]: r for r in client.get(f"/api/umbrellas/{u['id']}").json()["runs"]}
    assert runs[planned["id"]]["start"] == {"run": pre["id"], "version": None}
    client.delete(f"/api/projects/{planned['id']}")

    store = ProjectStore(tmp_path)
    _version(store, pre["id"], 1, "2026-01-01T00:00:00")
    anneal = client.post(f"/api/umbrellas/{u['id']}/runs",
                         json={"phase": "annealing", "start": {"run": pre["id"], "version": "0001"}}).json()
    assert anneal["phase"] == "annealing" and anneal["kind"] == "finetune"
    base = client.get(f"/api/projects/{anneal['id']}/steps/base").json()["values"]
    assert base["project"] == pre["id"] and base["version"] == f"{pre['id']}:0001"
    # Drawn from the chosen checkpoint before the base is taken over.
    runs = {r["id"]: r for r in client.get(f"/api/umbrellas/{u['id']}").json()["runs"]}
    assert runs[anneal["id"]]["start"] == {"run": pre["id"], "version": "0001"}

    # SFT may follow pre-training directly; annealing never follows SFT.
    sft = client.post(f"/api/umbrellas/{u['id']}/runs",
                      json={"phase": "sft", "name": "Chat", "start": {"run": pre["id"], "version": "0001"}}).json()
    assert sft["name"] == "Chat"
    _version(store, sft["id"], 1, "2026-01-02T00:00:00")
    r = client.post(f"/api/umbrellas/{u['id']}/runs",
                    json={"phase": "annealing", "start": {"run": sft["id"], "version": "0001"}})
    assert r.status_code == 409 and "Annealing starts from a checkpoint of Pre-training or Annealing" in \
        r.json()["detail"]

    # Only runs of the same project, of a phase it may follow, are offered as a base.
    options = client.get(f"/api/projects/{anneal['id']}/steps/base").json()["options"]["project"]
    assert [o["value"] for o in options] == [pre["id"]]

    listed = client.get("/api/umbrellas").json()
    assert listed[0]["runs"] == {"pretraining": 1, "annealing": 1, "sft": 1}
    assert listed[0]["checkpoints"] == {"pretraining": 1, "annealing": 0, "sft": 1}
    detail = client.get(f"/api/umbrellas/{u['id']}").json()
    assert {r["phase"] for r in detail["runs"]} == {"pretraining", "annealing", "sft"}
    assert client.get(f"/api/projects/{sft['id']}").json()["umbrella"]["name"] == "Pygeist"

    client.patch(f"/api/umbrellas/{u['id']}", json={"goal": "Answers Python questions"})
    assert client.get(f"/api/umbrellas/{u['id']}").json()["umbrella"]["goal"] == "Answers Python questions"

    # A guessed phase can be corrected, but pre-training stays the run that builds its model from scratch.
    assert client.patch(f"/api/projects/{sft['id']}", json={"phase": "annealing"}).json()["phase"] == "annealing"
    assert client.patch(f"/api/projects/{sft['id']}", json={"phase": "pretraining"}).status_code == 409

    assert client.delete(f"/api/umbrellas/{u['id']}").status_code == 204
    assert client.get("/api/umbrellas").json() == []
    assert client.get(f"/api/projects/{pre['id']}").status_code == 404


def test_a_run_made_on_its_own_gets_a_project(client):
    run = client.post("/api/projects", json={"name": "Solo"}).json()
    assert run["phase"] == "pretraining" and run["umbrella"]
    assert client.get(f"/api/umbrellas/{run['umbrella']}").json()["umbrella"]["name"] == "Solo"
