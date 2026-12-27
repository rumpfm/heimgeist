import json
import threading

import numpy as np
import pytest
from fastapi.testclient import TestClient

from heimgeist.api.app import create_app
from heimgeist.core.data.clean import TextCleaning, clean, groups, n_words, random_split, subsample
from heimgeist.core.data.formats import read_jsonl
from heimgeist.core.data.index import fingerprint
from heimgeist.core.jobs import JobManager
from heimgeist.core.progress import Cancelled
from heimgeist.core.project import ProjectStore
from heimgeist.steps.data import FORMAT_EXAMPLES, word_stats

# ---- cleaning -----------------------------------------------------------------------------------


def _arrays(texts):
    return (np.array([n_words(t) for t in texts], dtype=np.int32),
            np.array([fingerprint(t) for t in texts], dtype=np.uint64))


def test_text_cleaning():
    texts = [
        "",  # empty
        "a",  # too short
        "one two three four five six seven eight nine ten eleven",  # too long
        "Hello there.",
        "Hello there.",  # duplicate
        "this sentence is in the test set",  # overlap
        "Good morning everyone",
    ]
    words, hashes = _arrays(texts)
    r = clean(words, hashes, TextCleaning(min_words=2, max_words=10),
              eval_hashes=_arrays(["this sentence is in the test set"])[1])
    assert [(s.key, s.removed) for s in r.stages] == [
        ("empty", 1), ("too_short", 1), ("too_long", 1), ("duplicates", 1), ("overlap", 1)]
    assert [texts[i] for i in r.kept] == ["Hello there.", "Good morning everyone"]
    assert r.stages[0].example_at.tolist() == [0]


def test_random_split_and_subsample_are_deterministic():
    a = random_split(100, 0.1, 0.05, seed=1)
    assert all((x == y).all() for x, y in zip(a, random_split(100, 0.1, 0.05, seed=1), strict=True))
    assert [len(x) for x in a] == [85, 10, 5] and not set(a[0]) & set(a[1])
    sample = subsample(100, 20, seed=3)
    assert len(sample) == 20 and (sample == np.sort(sample)).all() and (sample == subsample(100, 20, seed=3)).all()
    with pytest.raises(ValueError):
        random_split(100, 0.6, 0.4)


def test_identical_texts_stay_together_in_a_random_split():
    keys = np.array([7] * 20 + list(range(100, 180)), dtype=np.uint64)  # 20 copies of one text, 80 others
    train, valid, test = random_split(100, 0.2, 0.2, seed=0, group=groups(keys, np.ones(100, dtype=bool)))
    assert len(train) + len(valid) + len(test) == 100
    homes = [set(range(20)) <= set(part.tolist()) for part in (train, valid, test)]
    assert sum(homes) == 1


def test_cancel():
    jobs = JobManager()
    started = threading.Event()

    def work(progress):
        started.set()
        while True:
            progress(None, "working")

    job = jobs.start("p", "s", work)
    started.wait(2)
    assert jobs.cancel(job.id)
    assert jobs.wait(job.id, 5).status == "cancelled"
    assert issubclass(Cancelled, Exception)


# ---- API: uploaded files ---------------------------------------------------------


@pytest.fixture
def app(tmp_path):
    jobs = JobManager()
    client = TestClient(create_app(ProjectStore(tmp_path / "projects"), cache_dir=tmp_path / "cache", jobs=jobs))
    return client, jobs


def new_project(client):
    return client.post("/api/projects", json={"name": "test"}).json()["id"]


def upload(client, pid, name, content: str):
    r = client.post(f"/api/projects/{pid}/uploads", files=[("files", (name, content.encode(), "text/plain"))])
    assert r.status_code == 201, r.text
    return r.json()[0]["name"]


def run(client, jobs, pid, values):
    r = client.post(f"/api/projects/{pid}/steps/data/run", json={"values": values})
    assert r.status_code == 202, r.text
    job = jobs.wait(r.json()["id"])
    assert job.status == "done", job.error
    return client.get(f"/api/projects/{pid}/steps/data").json()


def test_jsonl_upload(app):
    client, jobs = app
    pid = new_project(client)
    rows = [json.dumps({"id": i, "content": f"Line {i}, with a comma and some words."}) for i in range(300)]
    rows += [json.dumps({"id": 300, "content": "Thank you ."})] * 4
    name = upload(client, pid, "lines.jsonl", "\n".join(rows))
    values = {"source": "upload", "files": [name]}

    ev = client.post(f"/api/projects/{pid}/steps/data/evaluate", json={"values": values}).json()
    assert {o["value"] for o in ev["options"]["files"]} == {"lines.jsonl"}
    assert [(o["value"], o["default"]) for o in ev["options"]["learn_from"]] == [("id", False), ("content", True)]
    assert [p["type"] for p in ev["guide"]] == ["format_guide", "record_preview"]
    assert not [f for f in ev["findings"] if f["level"] == "error"]

    ev = run(client, jobs, pid, values)
    types = [p["type"] for p in ev["report"]]
    assert types[:3] == ["metrics", "funnel", "histograms"] and "records" in types
    dup = next(s for s in next(p for p in ev["report"] if p["type"] == "funnel")["data"]["stages"]
               if s["key"] == "duplicates")
    assert dup["removed"] >= 1
    q = client.get(f"/api/projects/{pid}/steps/data/query/records", params={"q": "line 12,", "split": "train"}).json()
    assert q["columns"][0]["key"] == "text"
    assert all("12," in r["text"] for r in q["rows"]) and q["total"] >= 1

    # A ticked field that does not exist is an error with a fix.
    ev = client.post(f"/api/projects/{pid}/steps/data/evaluate",
                     json={"values": {**values, "learn_from": ["nope"]}}).json()
    assert any(f["level"] == "error" and f["fix"] == {"learn_from": []} for f in ev["findings"])


def store_root(client) -> str:
    return str(client.app.state.projects_root)


def test_jsonl_upload_with_split_files(app):
    client, jobs = app
    pid = new_project(client)
    train = "\n".join(f'{{"text": "This is training text number {i}."}}' for i in range(150))
    test = "\n".join(f'{{"text": "This is test text number {i}."}}' for i in range(20))
    a, b = upload(client, pid, "my_train.jsonl", train), upload(client, pid, "my_test.jsonl", test)
    ev = run(client, jobs, pid, {"source": "upload", "files": [a, b]})
    metrics = next(p for p in ev["report"] if p["type"] == "metrics")
    assert "came with the data" in metrics["data"]["note"]
    q = client.get(f"/api/projects/{pid}/steps/data/query/records", params={"split": "test"}).json()
    assert q["total"] == 20

    # The prepared split files are artifacts: their raw lines, as stored.
    ins = client.get(f"/api/projects/{pid}/inspect", params={"path": "artifacts/data/train.jsonl"}).json()
    assert ins["kind"] == "jsonl" and ins["lines"][0]["text"].startswith('{"text": "This is training text')
    assert "dataset" not in ins
    # Showing a file in Finder is only for the run's own files.
    bad = client.post(f"/api/projects/{pid}/inspect/reveal", json={"path": "../../etc/passwd"})
    assert bad.status_code == 404


def test_upload_management(app):
    client, _ = app
    pid = new_project(client)
    assert "tokenizer" in [s["id"] for s in client.get(f"/api/projects/{pid}").json()["steps"]]
    name = upload(client, pid, "../../evil name?.jsonl", '{"a": 1}\n')
    assert name == "evil name_.jsonl"
    assert [f["name"] for f in client.get(f"/api/projects/{pid}/uploads").json()] == [name]
    assert client.delete(f"/api/projects/{pid}/uploads/{name}").status_code == 204
    assert client.get(f"/api/projects/{pid}/uploads").json() == []


def test_errors_are_reported(app):
    client, _ = app
    pid = new_project(client)
    base = f"/api/projects/{pid}/steps/data"
    ev = client.post(f"{base}/evaluate", json={"values": {"source": "upload"}}).json()
    assert any("Add a .jsonl file" in f["message"] for f in ev["findings"])
    for other in ("notes.txt", "table.csv"):
        txt = upload(client, pid, other, "hello\n")
        ev = client.post(f"{base}/evaluate", json={"values": {"source": "upload", "files": [txt]}}).json()
        assert any("only JSON Lines files (.jsonl)" in f["message"] for f in ev["findings"])
    name = upload(client, pid, "numbers.jsonl", '{"a": 1, "b": 2}\n{"a": 3, "b": 4}\n')
    ev = client.post(f"{base}/evaluate", json={"values": {"source": "upload", "files": [name]}}).json()
    assert any("No field with text found" in f["message"] for f in ev["findings"])
    r = client.post(f"{base}/run", json={"values": {"source": "upload", "files": [name]}})
    assert r.status_code == 409
    assert client.get(f"{base}/query/records").status_code == 404


def test_substeps_and_saving_while_editing(app):
    client, jobs = app
    pid = new_project(client)
    base = f"/api/projects/{pid}/steps/data"
    ev = client.get(base).json()
    assert [s["id"] for s in ev["substeps"]] == ["source", "columns", "cleaning", "splits", "prepare"]
    assert ev["substeps"][1]["title"] == "What to learn from"
    assert ev["substeps"][0]["help"] and ev["values"]["source"] == "upload"  # own files by default
    assert "source" in ev["substeps"][0]["fields"] and "learn_from" in ev["substeps"][1]["fields"]
    assert {o["value"] for o in ev["options"]["source"]} == {"catalog", "upload"}

    # Own files without a file: the source part is blocked, so the parts after it stay greyed out.
    values = {"source": "upload", "files": []}
    ev = client.post(f"{base}/evaluate", json={"values": values, "save": True}).json()
    assert ev["substeps"][0]["blocked"].startswith("Upload a .jsonl file")
    guide = next(p for p in ev["guide"] if p["type"] == "format_guide")
    assert guide["substep"] == "source"
    assert guide["data"]["split_files"] == ["name_train.jsonl", "name_valid.jsonl", "name_test.jsonl"]
    assert "UTF-8" in guide["help"]
    assert ev["saved"]

    lines = "\n".join(f'{{"text": "line number {i} of the text"}}' for i in range(100))
    name = upload(client, pid, "lines.jsonl", lines)
    values = {"source": "upload", "files": [name]}
    ev = client.post(f"{base}/evaluate", json={"values": values, "save": True}).json()
    assert not any(s["blocked"] for s in ev["substeps"]) and ev["saved"]
    assert client.get(base).json()["values"]["files"] == [name]  # saved

    # Invalid values are evaluated but not saved.
    ev = client.post(f"{base}/evaluate", json={"values": {**values, "valid_fraction": 2}, "save": True}).json()
    assert not ev["saved"] and client.get(base).json()["values"]["valid_fraction"] == 0.05


def test_words_are_whitespace_separated():
    stats = word_stats(["print(x) == y", "robot. robot"])
    assert stats["words"] == 5 and stats["different"] == 5


@pytest.mark.parametrize("example", FORMAT_EXAMPLES, ids=lambda e: e["label"])
def test_the_examples_shown_are_readable(tmp_path, example):
    f = tmp_path / "example.jsonl"
    f.write_text(example["code"])
    table = read_jsonl(f)
    assert table.n_rows == 1 and set(table.columns) in ({"text"}, {"user", "assistant"}, {"messages"})


def test_shapes_that_are_not_read_as_conversations_are_named(app):
    client, _ = app
    pid = new_project(client)
    messages = json.dumps({"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Yo"}]})
    typed = json.dumps({"text": "<|user|>Hi<|end|><|assistant|>Yo<|end|>"})
    for name, line, says in (("msgs.jsonl", messages, "several turns"), ("typed.jsonl", typed, "typed into")):
        f = upload(client, pid, name, "\n".join([line] * 30))
        ev = client.post(f"/api/projects/{pid}/steps/data/evaluate",
                         json={"values": {"source": "upload", "files": [f]}}).json()
        assert [w for w in ev["findings"] if w["level"] == "warning" and says in w["message"]], name
    ok = upload(client, pid, "ok.jsonl", "\n".join(json.dumps({"text": f"plain text {i}"}) for i in range(30)))
    ev = client.post(f"/api/projects/{pid}/steps/data/evaluate", json={"values": {"source": "upload", "files": [ok]}})
    assert not [w for w in ev.json()["findings"] if w["level"] == "warning"]


def test_every_ticked_value_is_a_record_of_its_own(app):
    client, jobs = app
    pid = new_project(client)
    chat = "\n".join(json.dumps({"user": f"Question {i}?", "assistant": f"Answer {i}."}) for i in range(100))
    notes = "\n".join(json.dumps({"text": f"A story about thing {i}."}) for i in range(100))
    a, b = upload(client, pid, "chat.jsonl", chat), upload(client, pid, "notes.jsonl", notes)
    base = f"/api/projects/{pid}/steps/data"
    values = {"source": "upload", "files": [a, b], "valid_fraction": 0.1, "test_fraction": 0.1}

    ev = client.post(f"{base}/evaluate", json={"values": values}).json()
    assert [o["value"] for o in ev["options"]["learn_from"] if o["default"]] == ["user", "assistant", "text"]
    glance = {m["key"]: m["value"] for m in ev["metrics"]}
    assert glance == {"train": 240, "total": 300, "held": 60, "removed": 0}
    assert not any("has no column" in f["message"] for f in ev["findings"])

    ev = run(client, jobs, pid, values)
    items = {i["label"]: i["value"] for i in next(p for p in ev["report"] if p["type"] == "metrics")["data"]["items"]}
    assert (items["Training records"], items["Validation records"], items["Test records"]) == (240, 30, 30)
    rows = [r for s in ("train", "valid", "test")
            for r in client.get(f"{base}/query/records", params={"split": s, "limit": 200}).json()["rows"]]
    rows += client.get(f"{base}/query/records", params={"split": "train", "offset": 200}).json()["rows"]
    texts = {(r["column"], r["text"]) for r in rows}
    assert {("user", "Question 3?"), ("assistant", "Answer 3."), ("text", "A story about thing 3.")} <= texts

    # Unticked fields are left out.
    ev = client.post(f"{base}/evaluate", json={"values": {**values, "learn_from": ["text"]}}).json()
    assert any("100 of 200 lines have nothing" in f["message"] for f in ev["findings"])


def test_only_identical_texts_count_as_repeats():
    texts = ["The sun rose.", "The sun rose slowly.", "the sun rose.", "The sun rose."]
    result = clean(*_arrays(texts), TextCleaning())
    assert [texts[i] for i in result.kept] == ["The sun rose.", "The sun rose slowly.", "the sun rose."]


@pytest.mark.parametrize("deduplicate", [True, False])
def test_shares_are_taken_from_the_cleaned_records(app, deduplicate):
    client, jobs = app
    pid = new_project(client)
    texts = [f"This is the unique sentence number {i} here." for i in range(800)]
    texts += [f"This repeated sentence number {i % 10} appears often." for i in range(200)]
    name = upload(client, pid, "t.jsonl", "\n".join(json.dumps({"text": t}) for t in texts))
    values = {"source": "upload", "files": [name], "deduplicate": deduplicate,
              "valid_fraction": 0.1, "test_fraction": 0.2}
    ev = run(client, jobs, pid, values)
    glance = {m["key"]: m["value"] for m in ev["metrics"]}
    usable = 810 if deduplicate else 1000
    assert glance == {"train": usable * 7 // 10, "held": usable * 3 // 10, "removed": 1000 - usable, "total": 1000}
    parts = {s: {r["text"] for offset in range(0, 800, 200) for r in client.get(
        f"/api/projects/{pid}/steps/data/query/records", params={"split": s, "limit": 200, "offset": offset}
    ).json()["rows"]} for s in ("train", "valid", "test")}
    assert not parts["train"] & (parts["valid"] | parts["test"])


def test_repeats_are_removed_across_columns_and_files(app):
    client, jobs = app
    pid = new_project(client)
    # "Sentence i" is a question in one file, an answer in the same file and a text in the other.
    qa = "\n".join(json.dumps({"user": f"Sentence number {i}.", "assistant": f"Sentence number {i + 50}."})
                   for i in range(100))
    notes = "\n".join(json.dumps({"text": f"Sentence number {i}."}) for i in range(200))
    a, b = upload(client, pid, "qa.jsonl", qa), upload(client, pid, "notes.jsonl", notes)
    ev = run(client, jobs, pid, {"source": "upload", "files": [a, b]})
    glance = {m["key"]: m["value"] for m in ev["metrics"]}
    assert glance["total"] == 400 and glance["removed"] == 200 and glance["train"] + glance["held"] == 200


# ---- large files --------------------------------------------------------------------------------


def test_parts_of_a_large_file_give_the_same_index(tmp_path, monkeypatch):
    from heimgeist.core.data import index

    lines = [json.dumps({"text": f"Record {i} " + "word " * (i % 37), "n": i}) for i in range(3000)]
    lines[500] = "not json"
    one, parts = tmp_path / "one", tmp_path / "parts"
    one.mkdir(), parts.mkdir()
    for d in (one, parts):
        (d / "big.jsonl").write_text("\n".join(lines) + "\n")
    whole = index.build_file_index(one / "big.jsonl")
    monkeypatch.setattr(index, "CHUNK_BYTES", 10_000)  # about 20 parts, cut in the middle of lines
    monkeypatch.setattr(index, "PARALLEL_FROM", 0)  # read by worker processes
    split = index.build_file_index(parts / "big.jsonl")
    for name in ("row_offset", "cell_row", "cell_col", "cell_words", "cell_hash"):
        assert (getattr(whole, name) == getattr(split, name)).all(), name
    assert whole.columns == split.columns and whole.warnings == split.warnings
    assert "line 501" in whole.warnings[0]
    data = index.combine([split])
    assert data.texts(np.array([0, 2])) == ["Record 0", "Record 1 word"]


def test_the_page_says_while_files_are_read(app, monkeypatch):
    from heimgeist.core.data import index

    client, _ = app
    pid = new_project(client)
    name = upload(client, pid, "notes.jsonl", "\n".join(json.dumps({"text": f"Note number {i}."}) for i in range(50)))
    release = threading.Event()
    build = index.build_file_index

    def slow(path, progress=lambda _: None):
        release.wait(5)
        return build(path, progress)

    monkeypatch.setattr(index, "build_file_index", slow)
    monkeypatch.setattr(index, "WAIT_SECONDS", 0.0)
    base = f"/api/projects/{pid}/steps/data"
    ev = client.post(f"{base}/evaluate", json={"values": {"source": "upload", "files": [name]}, "save": True}).json()
    assert ev["reading"]["message"] == "Reading notes.jsonl…"
    assert ev["substeps"][0]["blocked"] == "Wait until the files are read."
    assert not [f for f in ev["findings"] if f["level"] == "error"]
    release.set()
    monkeypatch.setattr(index, "WAIT_SECONDS", 5.0)
    ev = client.get(base).json()
    assert ev["reading"] is None and {m["key"]: m["value"] for m in ev["metrics"]}["total"] == 50


# ---- what the page shows matches what is done ---------------------------------------------------


@pytest.mark.parametrize("kind", ["texts", "pairs", "messages"])
def test_duplicate_examples_are_what_the_filter_removes(tmp_path, kind):
    from heimgeist.core.data import index
    from heimgeist.steps.data import DUPLICATE_EXAMPLES, DataConfig, Loaded, resolve_columns, selected, view

    examples = DUPLICATE_EXAMPLES[kind]
    f = tmp_path / "d.jsonl"
    f.write_text("\n".join(line for line, _, _ in examples) + "\n")
    data = index.combine([index.build_file_index(f)])
    cfg = DataConfig(shape="texts" if kind == "texts" else "conversations",
                     learn_from=["text"] if kind == "texts" else [])
    sel = resolve_columns(cfg, Loaded(data=data, columns=dict(data.kinds)))
    v = view(data, sel)
    cells = selected(v, sel)
    assert len(cells) == len(examples)
    kept = set(clean(v.cell_words[cells], v.cell_hash[cells], TextCleaning(remove_eval_overlap=False)).kept.tolist())
    assert [i not in kept for i in range(len(examples))] == [dup for _, dup, _ in examples]


def test_a_conversation_is_measured_by_its_turns(tmp_path):
    from heimgeist.core.data import index

    line = {"messages": [{"role": "user", "content": "Say hi"}, {"role": "assistant", "content": "Hi there you"}]}
    f = tmp_path / "c.jsonl"
    f.write_text(json.dumps(line) + "\n")
    data = index.conversations(index.combine([index.build_file_index(f)]), "messages")
    assert data.cell_words.tolist() == [5] and data.cell_chars.tolist() == [len("Say hi\nHi there you")]


def _marked(panel):
    return [(s["mark"], s["text"]) for s in panel["data"]["segments"] if s.get("mark")]


def test_one_line_is_shown_with_what_training_uses(app):
    client, _ = app
    pid = new_project(client)
    base = f"/api/projects/{pid}/steps/data/evaluate"
    lines = [json.dumps({"id": i, "user": f"Question {i}?", "assistant": f"Answer {i}.", "split": "train"})
             for i in range(50)]
    lines[0] = json.dumps({"id": 0, "user": "Question 0?"})  # no answer: not the line shown
    name = upload(client, pid, "qa.jsonl", "\n".join(lines))

    ev = client.post(base, json={"values": {"source": "upload", "files": [name], "learn_from": ["user"]}}).json()
    panel = next(p for p in ev["guide"] if p["type"] == "record_preview")
    assert panel["substep"] == "columns" and panel["data"]["where"] == "qa.jsonl, line 1"
    assert _marked(panel) == [("learned", "Question 0?")]

    ev = client.post(base, json={"values": {"source": "upload", "files": [name], "shape": "conversations",
                                            "split_mode": "provided"}}).json()
    panel = next(p for p in ev["guide"] if p["type"] == "record_preview")
    assert panel["data"]["where"] == "qa.jsonl, line 2"
    assert _marked(panel) == [("read", "Question 1?"), ("learned", "Answer 1."), ("split", "train")]
    assert ev["disabled"].keys() == {"valid_fraction", "test_fraction"}
    provided = next(o for o in ev["options"]["split_mode"] if o["value"] == "provided")
    assert provided["hint"] == "train 50 · valid 0 · test 0"

    ev = client.post(base, json={"values": {"source": "upload", "files": [name], "split_mode": "random"}}).json()
    assert ev["disabled"] == {}


def test_messages_preview_marks_only_what_is_used():
    from heimgeist.core.data.preview import messages_preview

    line = json.dumps({"messages": [
        {"role": "assistant", "content": "Welcome"},  # an answer before any question: left out
        {"role": "system", "content": "Be brief"},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"},
        {"role": "system", "content": "Late"},  # after the first question: left out
        {"role": "user", "content": "Bye?"},  # no answer after it: left out
    ]})
    shown = messages_preview(line, "messages", with_split=False)
    marked = [(s["mark"], s["text"]) for s in shown if s["mark"]]
    assert marked == [("read", "Be brief"), ("read", "Hi"), ("learned", "Hello")]


def test_split_by_file_names_is_explained(app):
    client, _ = app
    pid = new_project(client)
    base = f"/api/projects/{pid}/steps/data/evaluate"
    a = upload(client, pid, "s_train.jsonl", "\n".join(json.dumps({"text": f"Train text {i}."}) for i in range(40)))
    b = upload(client, pid, "s_test.jsonl", "\n".join(json.dumps({"text": f"Test text {i}."}) for i in range(10)))
    c = upload(client, pid, "extra.jsonl", "\n".join(json.dumps({"text": f"Extra text {i}."}) for i in range(10)))
    ev = client.post(base, json={"values": {"source": "upload", "files": [a, b]}}).json()
    assert {o["value"]: o["hint"].split(" · ")[-1] for o in ev["options"]["files"]}[b] == "test"
    assert ev["disabled"].keys() == {"valid_fraction", "test_fraction"}  # automatic: the names decide
    auto = next(o for o in ev["options"]["split_mode"] if o["value"] == "auto")
    assert auto["hint"] == "provided"

    ev = client.post(base, json={"values": {"source": "upload", "files": [a, b, c]}}).json()
    assert any(f["level"] == "warning" and "(not extra.jsonl)" in f["message"] for f in ev["findings"])
    assert ev["disabled"] == {}


def test_help_examples_are_what_str_split_gives():
    from heimgeist.steps.data import WORD_EXAMPLES, DataConfig

    help_text = DataConfig.model_fields["min_words"].description
    for value, _ in WORD_EXAMPLES:
        assert f"`{value}` → {len(json.loads(value).split())}:" in help_text


def test_shuffle_lines_mixes_and_keeps_every_line(tmp_path):
    from heimgeist.core.data.splits import shuffle_lines

    lines = [f'{{"text": "record {i}"}}\n' for i in range(5000)]
    for bucket in (1 << 30, 4096):  # in memory, and in buckets on disk
        f = tmp_path / f"s{bucket}.jsonl"
        f.write_text("".join(lines))
        shuffle_lines(f, seed=3, bucket_bytes=bucket)
        out = f.read_text().splitlines(keepends=True)
        assert sorted(out) == sorted(lines) and out != lines
        assert sum(a == b for a, b in zip(out, lines, strict=True)) < 50  # really mixed, not a few swaps
        assert [p.name for p in tmp_path.iterdir() if p.name.startswith(f.name)] == [f.name]  # no leftovers
        again = tmp_path / "again.jsonl"
        again.write_text("".join(lines))
        shuffle_lines(again, seed=3, bucket_bytes=bucket)
        assert again.read_text().splitlines(keepends=True) == out  # same seed, same order
        again.unlink()
