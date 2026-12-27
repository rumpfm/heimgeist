"""Questions and answers: one record per row, learned and scored on the answer only, asked as in training."""

import importlib
import json
import sys

import numpy as np
import torch
from test_data import app, upload  # noqa: F401  (app is a fixture)
from test_export import export
from test_finetune import base_project  # noqa: F401  (a fixture)
from test_model import _wait

from heimgeist.core import tokenfile
from heimgeist.core.conversation import encode_record, question_ids
from heimgeist.core.evaluate import build_record_stream, score
from heimgeist.core.model.transformer import ModelConfig, Transformer
from heimgeist.core.tokenizers import Normalizer, TrainOptions, train, word_counts
from heimgeist.core.tokenizers.model import ASSISTANT, END, EOS, USER
from heimgeist.core.training import IGNORE, TokenStream

ANIMALS = ["cat", "dog", "bird", "fish", "cow", "fox"]
ROWS = [{"user": f"the {a} {i}?", "assistant": f"the {a} says {a * 2} {i % 5}."}  # short: test models see 32
        for i in range(60) for a in ANIMALS]


def _tokenizer(tmp_path):
    texts = [r["user"] + "\n" + r["assistant"] for r in ROWS]
    tok = train(word_counts(texts, Normalizer()), TrainOptions(algorithm="bpe", vocab_size=120))
    tok.save(tmp_path / "tok.json")
    return tok, tmp_path / "tok.json"


def test_only_the_answer_and_its_end_are_learned(tmp_path):
    tok, _ = _tokenizer(tmp_path)
    ids, mask = encode_record(tok, ROWS[0])
    q = question_ids(tok, ROWS[0]["user"])
    assert q[0] == tok.ids[USER] and q[-2:] == [tok.ids[END], tok.ids[ASSISTANT]]
    assert ids[: len(q)] == q and ids[-1] == tok.ids[END]
    assert mask == [0] * len(q) + [1] * (len(ids) - len(q))
    ids, mask = encode_record(tok, {"text": "the cat"})
    assert ids == tok.encode("the cat") and mask == [1] * len(ids)


def _split(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps({**r, "text": r.get("text") or r["user"] + "\n" + r["assistant"]}) + "\n"
                            for r in records), encoding="utf-8")
    return path


def test_token_files_keep_a_mask_across_parts(tmp_path, monkeypatch):
    tok, tok_path = _tokenizer(tmp_path)
    mixed = [{"text": "the cat says hello"} if i % 3 == 0 else r for i, r in enumerate(ROWS[:90])]
    split = _split(tmp_path / "out" / "data" / "train.jsonl", mixed)
    whole = tokenfile.encoded(split, tok_path, tmp_path / "a")
    monkeypatch.setattr(tokenfile, "PARALLEL_FROM", 0)
    monkeypatch.setattr(tokenfile, "CHUNK_BYTES", 300)  # many parts: some hold only plain text
    parts = tokenfile.encoded(split, tok_path, tmp_path / "b")
    assert whole.mask is not None and parts.mask is not None
    assert np.array_equal(np.asarray(whole.mask), np.asarray(parts.mask))
    expected_ids, expected_mask = [], []
    for r in mixed:
        ids, mask = encode_record(tok, r)
        expected_ids += [*ids, tok.ids[EOS]]
        expected_mask += [*mask, 1 if "user" not in r else 0]
    assert np.asarray(whole.ids).tolist() == expected_ids and np.asarray(whole.mask).tolist() == expected_mask

    plain = _split(tmp_path / "out" / "data" / "valid.jsonl", [{"text": "the cat"}] * 5)
    assert tokenfile.encoded(plain, tok_path, tmp_path / "a").mask is None  # plain text: every token counts


def test_masked_targets_leave_the_loss():
    ids = np.arange(40, dtype=np.int32) % 10
    mask = np.zeros(40, dtype=np.uint8)
    mask[20:] = 1
    _, y = TokenStream(ids, mask).windows(np.array([0, 15]), 10)
    assert (y[0] == IGNORE).all()  # targets 1..10: only read
    assert (y[1, :4] == IGNORE).all() and (y[1, 4:] != IGNORE).all()  # targets 16..25: from 20 on learned
    model = Transformer(ModelConfig(vocab_size=10, d_model=16, n_layers=1, n_heads=2, d_ff=32, max_seq_len=10))
    _, loss = model(torch.zeros(1, 10, dtype=torch.long), torch.full((1, 10), IGNORE))
    assert loss is not None and loss.item() == 0.0  # nothing to learn is no loss, not 0 / 0


def test_scores_count_only_answers(tmp_path):
    tok, _ = _tokenizer(tmp_path)
    model = Transformer(ModelConfig(vocab_size=tok.size, d_model=16, n_layers=1, n_heads=2, d_ff=32, max_seq_len=32))
    ids, mask, chars, used = build_record_stream(ROWS[:20], tok, 10_000)
    s = score(model, ids, chars, 32, mask=mask)
    assert used == 20 and s.tokens == sum(mask[1:])
    assert chars == sum(len(r["assistant"]) + 1 for r in ROWS[:20])
    assert s.tokens == sum(n for _, n in s.by_position)


def test_questions_and_answers_end_to_end(app, base_project, tmp_path, monkeypatch):  # noqa: F811
    """A model trained on text is fine-tuned on questions and answers, evaluated on answers, and asked."""
    client, jobs = app
    umbrella = client.get(f"/api/projects/{base_project}").json()["project"]["umbrella"]
    pid = client.post("/api/projects", json={"name": "asked", "kind": "finetune", "umbrella": umbrella}).json()["id"]
    base = f"/api/projects/{pid}/steps"
    name = upload(client, pid, "qa.jsonl", "\n".join(json.dumps(r) for r in ROWS))

    # As texts, Heimgeist offers to keep each question with its answer.
    ev = client.post(f"{base}/data/evaluate", json={"values": {"source": "upload", "files": [name]}}).json()
    tip = next(f for f in ev["findings"] if f["params"] == ["shape"])
    assert tip["fix"] == {"shape": "conversations"}
    values = {"source": "upload", "files": [name], "shape": "conversations"}
    ev = client.post(f"{base}/data/evaluate", json={"values": values}).json()
    assert not [f for f in ev["findings"] if f["level"] == "error"]
    assert next(m for m in ev["metrics"] if m["key"] == "total")["value"] == len(ROWS)  # one record per row
    assert ev["options"]["question_column"][0]["label"] == "Automatic (user)"

    _wait(client, jobs, pid, "data", values)
    page = client.get(f"{base}/data/query/records", params={"split": "train", "limit": 2}).json()
    assert [c["key"] for c in page["columns"]][:2] == ["user", "assistant"]
    assert {"user", "assistant", "text"} <= set(page["rows"][0])

    _wait(client, jobs, pid, "base", {"source": "project", "project": base_project})

    _wait(client, jobs, pid, "training", {"steps": 30, "batch_size": 8, "device": "cpu"})
    trained = json.loads((tmp_path / "projects" / pid / "artifacts" / "training" / "training.json").read_text())
    assert trained["conversation"] is True
    live = trained["history"]["samples"][-1]["text"]  # the live sample answers the first validation question
    assert live["prompt"].startswith("<|user|>") and "<|end|>" not in live["continuation"]

    vid = client.get(f"/api/projects/{pid}/versions").json()[0]["id"]

    # In the chat window it is asked as in training: only the answer is shown.

    def chat(messages, tokens):
        body = {"run": pid, "version": vid, "mode": "chat", "temperature": 0, "max_tokens": tokens,
                "messages": [{"role": r, "content": c} for r, c in messages]}
        return [json.loads(x) for x in client.post("/api/chat", json=body).text.splitlines()]

    lines = chat([("user", "What does the dog say?")], 20)
    gui_answer = "".join(x.get("text", "") for x in lines)
    assert lines[-1]["done"] and "What does" not in gui_answer
    # A follow-up is asked with the conversation so far; what no longer fits into the context is left out.
    history = [["the dog 1?", "the dog says"]]  # in words the tokenizer knows: few tokens
    lines = chat([("user", history[0][0]), ("assistant", history[0][1]), ("user", "the cat 2?")], 3)
    follow_up = "".join(x.get("text", "") for x in lines)
    assert lines[0]["dropped_turns"] == 0 and lines[-1]["done"]
    long = [("user", "the cat " * 6), ("assistant", "the dog " * 6)] * 4  # far more than a context of 32 tokens
    assert chat([*long, ("user", "the cat 2?")], 3)[0]["dropped_turns"] == 4

    _, folder = export(client, pid, tmp_path, monkeypatch, name="asked-model", precision="float32")
    assert json.loads((folder / "config.json").read_text())["conversation"] is True
    sys.path.insert(0, str(folder))
    try:
        runtime = importlib.import_module("heimgeist_runtime")
        model = runtime.load(folder)
        assert model.conversation
        assert model.ask("What does the dog say?", max_tokens=20, temperature=0) == gui_answer
        assert model.ask("the cat 2?", max_tokens=3, temperature=0,
                         history=[tuple(t) for t in history]) == follow_up
    finally:
        sys.path.remove(str(folder))
        for mod in [m for m in sys.modules if m.startswith("heimgeist_runtime")]:
            del sys.modules[mod]


def test_data_prepared_as_texts_stays_up_to_date():
    """Projects prepared before questions and answers existed must not look out of date."""
    from heimgeist.steps.data import DataConfig, DataStep

    before = {"source": "upload", "dataset": "tiny-shakespeare", "files": ["a.jsonl"], "learn_from": [],
              "min_words": 1, "max_words": None, "deduplicate": True, "remove_eval_overlap": True,
              "split_mode": "auto", "valid_fraction": 0.05, "test_fraction": 0.05, "max_examples": None, "seed": 0}
    assert DataStep().run_signature(DataConfig(**before), None) == before
    asked = DataStep().run_signature(DataConfig(**before, shape="conversations"), None)
    assert asked["shape"] == "conversations" and "learn_from" not in asked
