"""The file explorer and inspector: what a run produced, and what is inside."""

import json

import torch
from fastapi.testclient import TestClient

from heimgeist.api.app import create_app
from heimgeist.core.project import ProjectStore
from heimgeist.core.tokenizers.model import BYTE_TO_CHAR


def test_files_and_what_is_inside(tmp_path):
    store = ProjectStore(tmp_path)
    client = TestClient(create_app(store))
    run = client.post("/api/projects", json={"name": "R"}).json()["id"]
    d = tmp_path / run / "artifacts"
    (d / "tokenizer").mkdir(parents=True)
    vocab = ["<pad>", "a", "".join(BYTE_TO_CHAR[b] for b in " é".encode())]
    (d / "tokenizer" / "shared.json").write_text(json.dumps({
        "format": "heimgeist-tokenizer/1", "algorithm": "byte_bpe", "specials": ["<pad>"], "vocab": vocab,
        "merges": [["a", "b"]], "scores": {}}))
    (d / "tokenizer" / "tokenizer.json").write_text(json.dumps({"tokenizers": {"s": {"file": "shared.json"}}}))
    (d / "training").mkdir()
    torch.save({"tok_emb": torch.arange(6, dtype=torch.float32).reshape(3, 2), "norm.weight": torch.ones(2),
                "blocks.0.attn.q.weight": torch.arange(400, dtype=torch.float32).reshape(20, 20),
                "cube": torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)},
               d / "training" / "model.pt")
    (d / "training" / "meta.json").write_text("{}")
    (d / "architecture").mkdir()
    (d / "architecture" / "model.json").write_text(json.dumps({"config": {"d_model": 20, "n_heads": 2}}))
    (d / "data").mkdir()
    (d / "data" / "train.jsonl").write_text("".join(json.dumps({"text": f"line {i}"}) + "\n" for i in range(150)))
    (d / ".tokens").mkdir()
    (d / ".tokens" / "cache.bin").write_bytes(b"x")

    listed = client.get(f"/api/projects/{run}/files").json()
    # Caches and bookkeeping (meta.json, the tokenizer manifest) stay hidden; model.json is shown as a summary.
    assert [f["path"] for f in listed] == [
        "artifacts/architecture/summary", "artifacts/data/train.jsonl", "artifacts/tokenizer/shared.json",
        "artifacts/training/model.pt"]
    assert listed[1]["what"].startswith("The training split")

    ins = lambda path, **q: client.get(f"/api/projects/{run}/inspect", params={"path": path, **q})  # noqa: E731
    w = ins("artifacts/training/model.pt", tensor="tok_emb", row="1").json()
    assert w["kind"] == "tensors" and w["total"] == 6 + 2 + 400 + 24
    assert w["about"]["what"].startswith("The trained weights") and "torch.load" in w["about"]["more"]
    assert w["tensors"][0] == {"name": "tok_emb", "role": "token embedding", "shape": [3, 2], "dtype": "float32",
                               "numel": 6, "bytes": 24}
    v = w["tensor"]
    assert v["values"] == [[2.0, 3.0], [4.0, 5.0]] and v["row_labels"] == ["a", "▁é"]
    assert [x["name"] for x in v["dims"]] == ["token", "embedding dimension"]
    assert ins("artifacts/training/model.pt", tensor="tok_emb", find="▁é").json()["tensor"]["window"]["row"] == 2

    # A window can be moved over rows and columns; head features are named head·feature.
    q = ins("artifacts/training/model.pt", tensor="blocks.0.attn.q.weight", row="15", col="10").json()["tensor"]
    assert q["role"] == "attention · query" and "layer 0" in q["what"]
    assert q["window"] == {"row": 15, "col": 10, "rows": 5, "cols": 10, "rows_total": 20, "cols_total": 20}
    assert q["values"][0][0] == 15 * 20 + 10 and q["row_labels"][:2] == ["h1·5", "h1·6"]
    # More dimensions: the matrix of the last two at the chosen index of the others.
    c = ins("artifacts/training/model.pt", tensor="cube", at="1").json()["tensor"]
    assert c["at"] == [1] and c["values"][0] == [12.0, 13.0, 14.0, 15.0]
    # A vector is shown in rows of 16.
    n = ins("artifacts/training/model.pt", tensor="norm.weight").json()["tensor"]
    assert n["layout"] == "wrapped" and n["values"] == [[1.0, 1.0]]

    t = ins("artifacts/tokenizer/shared.json").json()
    assert t["kind"] == "tokenizer" and t["vocab_size"] == 3
    entry = {"id": 2, "stored": vocab[2], "text": "▁é", "bytes": "20 c3 a9", "special": False, "part": "base"}
    assert t["vocab"]["entries"][2] == entry
    assert "merges" not in t  # the page shows the vocabulary only
    assert [(p["id"], p["count"]) for p in t["parts"]] == [("special", 1), ("base", 2)]
    base = ins("artifacts/tokenizer/shared.json", part="base").json()["vocab"]
    assert base["matches"] == 2 and [e["part"] for e in base["entries"]] == ["base", "base"]

    page = ins("artifacts/data/train.jsonl").json()
    assert page["total_lines"] == 150 and page["exact"] and len(page["lines"]) == 100
    rest = ins("artifacts/data/train.jsonl", cursor=page["next"]["cursor"], line=page["next"]["line"]).json()
    assert rest["lines"][0] == {"number": 101, "text": '{"text": "line 100"}', "cut": 0} and rest["next"] is None

    for bad in ("project.json", "artifacts/../project.json", "artifacts/.tokens/cache.bin", "uploads/x.jsonl",
                "artifacts/training/meta.json"):
        assert ins(bad).status_code == 404


def test_steps_with_results_list_a_summary_page(tmp_path):
    from types import SimpleNamespace

    from heimgeist.core import inspector

    run = tmp_path / "run"
    (run / "artifacts" / "data").mkdir(parents=True)
    (run / "artifacts" / "tokenizer").mkdir(parents=True)
    (run / "artifacts" / "data" / "stats.json").write_text("{}")
    steps = [SimpleNamespace(id="data", title="Data"), SimpleNamespace(id="tokenizer", title="Tokenizer")]
    pages = [f for f in inspector.list_files(run, steps) if f.get("view") == "summary"]
    assert [(f["path"], f["step"]) for f in pages] == [("artifacts/data/summary", "data")]
    (run / "artifacts" / "tokenizer" / "stats.json").write_text("{}")
    assert len([f for f in inspector.list_files(run, steps) if f.get("view")]) == 2


def test_vocab_parts():
    from heimgeist.core.tokenizers.model import vocab_parts

    vocab = ["<pad>", "<unk>", "a", "b", "▁", "ab", "▁a"]
    parts = vocab_parts("bpe", vocab, 2)
    assert [(p["id"], p["start"], p["count"]) for p in parts] == [("special", 0, 2), ("base", 2, 3), ("learned", 5, 2)]
    assert [p["id"] for p in vocab_parts("unigram", vocab, 2)] == ["special", "base"]
