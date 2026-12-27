import importlib
import json
import sys
import zipfile

from test_data import app  # noqa: F401  (app is a fixture)
from test_model import _wait
from test_training import _project_with_model

from heimgeist.core.export_runtime import runtime_sources


def test_runtime_does_not_need_heimgeist():
    src = runtime_sources()
    assert set(src) == {"__init__.py", "transformer.py", "tokenizer.py", "text.py"}
    assert "from .text import" in src["tokenizer.py"]
    assert all("heimgeist." not in s for s in src.values())


def export(client, pid, home, monkeypatch, **body):
    """Export the run's newest checkpoint into home/Downloads; returns the answer and the unzipped folder."""
    monkeypatch.setenv("HOME", str(home))
    (home / "Downloads").mkdir(exist_ok=True)
    vid = client.get(f"/api/projects/{pid}/versions").json()[0]["id"]
    r = client.post(f"/api/projects/{pid}/versions/{vid}/export", json=body)
    assert r.status_code == 200, r.text
    out = r.json()
    with zipfile.ZipFile(out["path"]) as zf:
        zf.extractall(home / "unzipped")
    return out, home / "unzipped" / body.get("name", "my-model")


def test_export_end_to_end(app, tmp_path, monkeypatch):  # noqa: F811
    client, jobs = app
    pid = _project_with_model(client, jobs)
    assert "export" not in [s["id"] for s in client.get(f"/api/projects/{pid}").json()["steps"]]
    _wait(client, jobs, pid, "architecture", {"n_layers": 1, "n_heads": 2})
    _wait(client, jobs, pid, "training", {"steps": 30, "batch_size": 8, "device": "cpu"})

    vid = client.get(f"/api/projects/{pid}/versions").json()[0]["id"]
    bad = client.post(f"/api/projects/{pid}/versions/{vid}/export", json={"name": "../x"})
    assert bad.status_code == 422
    assert client.post(f"/api/projects/{pid}/versions/9999/export", json={}).status_code == 404

    # Packed and tested in a separate Python, then saved as a zip in Downloads; nothing stays in the run.
    out, folder = export(client, pid, tmp_path, monkeypatch, name="tiny-model", precision="float32",
                         strategy="top_k", top_k=20, temperature=0.7)
    assert out["path"] == str(tmp_path / "Downloads" / "tiny-model.zip") and out["sample"] and out["bytes"] > 0
    assert {"model.pt", "generate.py", "heimgeist_runtime/__init__.py"} <= set(out["files"])
    assert not (client.app.state.projects_root / pid / "artifacts" / "export").exists()

    # The exported runtime writes what the app writes from the same checkpoint (greedy decoding).
    body = {"run": pid, "version": vid, "messages": [{"role": "user", "content": "the cat"}], "mode": "complete",
            "max_tokens": 12, "temperature": 0}
    app_text = "".join(json.loads(x).get("text", "") for x in client.post("/api/chat", json=body).text.splitlines())
    sys.path.insert(0, str(folder))
    try:
        runtime = importlib.import_module("heimgeist_runtime")
        model = runtime.load(folder)
        assert model.decoding == {"temperature": 0.7, "top_p": 1.0, "top_k": 20, "strategy": "top_k"}
        assert model.generate("the cat", max_tokens=12, temperature=0, stop_at_end=False) == app_text
    finally:
        sys.path.remove(str(folder))
        for mod in [m for m in sys.modules if m.startswith("heimgeist_runtime")]:
            del sys.modules[mod]

    # A second export with the same name does not overwrite the first.
    again = client.post(f"/api/projects/{pid}/versions/{vid}/export", json={"name": "tiny-model"}).json()
    assert again["path"].endswith("tiny-model (2).zip")
    assert client.post("/api/reveal", json={"path": "/etc/passwd"}).status_code == 400


def test_weights_stored_as_trained():
    from heimgeist.core.package import ExportRequest, as_trained, default_name

    assert ExportRequest().precision == "auto"
    assert as_trained({}) == "float32"
    for trained, stored in [("fp32", "float32"), ("bf16", "float16"), ("fp16", "float16")]:
        assert as_trained({"train_config": {"precision": trained}}) == stored
    assert default_name("Pygeist tiny / fine-tuned") == "Pygeist-tiny-fine-tuned"
    assert default_name("???") == "my-model"
