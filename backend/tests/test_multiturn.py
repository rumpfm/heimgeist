"""Conversations with several turns, and training windows aligned to records."""

import json
import time

import numpy as np
from test_conversation import _tokenizer
from test_data import app, new_project, upload  # noqa: F401  (app is a fixture)
from test_model import _wait

from heimgeist.core.conversation import (
    conversation_ids,
    encode_record,
    learned_chars,
    normalize_messages,
    question_ids,
)
from heimgeist.core.tokenizers.model import END, EOS
from heimgeist.core.training import IGNORE, TokenStream


def _msg(role, content):
    return {"role": role, "content": content}


def test_messages_are_read_in_the_usual_spellings():
    assert normalize_messages([_msg("user", "hi"), _msg("assistant", "yo")]) == [_msg("user", "hi"),
                                                                                 _msg("assistant", "yo")]
    sharegpt = [{"from": "system", "value": "Be brief."}, {"from": "human", "value": "hi"},
                {"from": "gpt", "value": "yo"}, {"from": "human", "value": "bye"}]
    assert normalize_messages(json.dumps(sharegpt)) == [_msg("user", "Be brief.\n\nhi"), _msg("assistant", "yo")]
    merged = [_msg("assistant", "lost"), _msg("user", "a"), _msg("user", "b"), _msg("assistant", "c"),
              _msg("user", " "), _msg("assistant", "d")]
    assert normalize_messages(merged) == [_msg("user", "a\n\nb"), _msg("assistant", "c\n\nd")]
    for bad in ("not json", "[1, 2]", [_msg("user", "only a question")], [{"role": "robot", "content": "x"}],
                {"role": "user"}):
        assert normalize_messages(bad) is None, bad


def test_every_answer_is_learned_with_the_turns_before_it(tmp_path):
    tok, _ = _tokenizer(tmp_path)
    msgs = [_msg("user", "the cat 1?"), _msg("assistant", "the cat says catcat 1."),
            _msg("user", "the dog 2?"), _msg("assistant", "the dog says dogdog 2.")]
    rec = {"text": "…", "user": msgs[0]["content"], "assistant": msgs[1]["content"], "messages": msgs}
    ids, mask = encode_record(tok, rec)
    q1, q2 = (question_ids(tok, m["content"]) for m in msgs[0::2])
    a1, a2 = ([*tok.encode(m["content"]), tok.ids[END]] for m in msgs[1::2])
    assert ids == q1 + a1 + q2 + a2
    assert mask == [0] * len(q1) + [1] * len(a1) + [0] * len(q2) + [1] * len(a2)
    assert learned_chars(rec) == len(msgs[1]["content"]) + len(msgs[3]["content"])
    # Asked later, the conversation so far is written the same way, up to the next answer.
    assert conversation_ids(tok, [(msgs[0]["content"], msgs[1]["content"])], msgs[2]["content"]) == q1 + a1 + q2


def test_windows_start_at_a_record_and_hold_whole_records():
    # Records of 5, 7, 3, 9 and 4 tokens, each followed by an end-of-text token; everything is learned.
    lengths = np.array([5, 7, 3, 9, 4])
    ids = np.arange(int((lengths + 1).sum()), dtype=np.int32)
    stream = TokenStream(ids, np.ones(len(ids), dtype=np.uint8), lengths)
    starts, ends = stream.starts.tolist(), stream.ends.tolist()
    assert starts == [0, 6, 14, 18, 28] and ends == [5, 13, 17, 27, 32]
    packed = stream.packed(10).tolist()
    assert packed == [0, 6, 14, 18, 22]  # each starts at a record; the last is moved back to end with the text
    _, y = stream.windows(np.array(packed), 10)
    targets = [[int(ids[s + 1 + t]) if v != IGNORE else None for t, v in enumerate(row)] for s, row in
               zip(packed, y.tolist(), strict=True)]
    assert targets[0] == [1, 2, 3, 4, 5, None, None, None, None, None]  # the next record does not fit: next window
    assert targets[1] == [7, 8, 9, 10, 11, 12, 13, None, None, None]
    assert targets[2] == [15, 16, 17, None, None, None, None, None, None, None]
    assert targets[3] == [19, 20, 21, 22, 23, 24, 25, 26, 27, None]
    assert targets[4] == [None] * 6 + [29, 30, 31, 32]  # only the last record: the one before was learned already
    long = TokenStream(ids, np.ones(len(ids), dtype=np.uint8), lengths)
    _, y = long.windows(np.array([18]), 5)  # a record longer than the window is learned as far as it goes
    assert (y != IGNORE).all()
    # Every pass reads each packed window once, in a new order.
    gen = np.random.default_rng(0)
    seen = stream.next_starts(8, 10, gen).tolist()
    assert sorted(seen[:5]) == packed and len(set(seen[5:])) == 3 and set(seen[5:]) <= set(packed)
    assert set(stream.batch(6, 10, gen)[0][:, 0].tolist()) <= {int(ids[s]) for s in packed}


def test_conversations_with_several_turns_end_to_end(app):  # noqa: F811
    client, jobs = app
    pid = new_project(client)
    animals = ["cat", "dog", "bird", "fish"]
    lines = []
    for i in range(160):
        a, b = animals[i % 4], animals[(i // 4) % 4]
        turns = [_msg("user", f"the {a} {i}?"), _msg("assistant", f"the {a} says {a}."),
                 _msg("user", f"and the {b}?"), _msg("assistant", f"the {b} says {b}.")]
        lines.append(json.dumps({"messages": turns[: 2 + 2 * (i % 2)], "source": "test"}))
    lines.append(json.dumps({"messages": [_msg("user", "no answer")], "source": "test"}))
    name = upload(client, pid, "chats.jsonl", "\n".join(lines))
    base = f"/api/projects/{pid}/steps"

    ev = client.post(f"{base}/data/evaluate", json={"values": {"source": "upload", "files": [name]}}).json()
    hint = next(f for f in ev["findings"] if "several turns" in f["message"])
    assert hint["fix"] == {"shape": "conversations"}
    values = {"source": "upload", "files": [name], "shape": "conversations", "valid_fraction": 0.1,
              "test_fraction": 0.1}
    ev = client.post(f"{base}/data/evaluate", json={"values": values}).json()
    assert not [f for f in ev["findings"] if f["level"] in ("error", "warning")], ev["findings"]
    assert any(f["level"] == "info" and "several turns" in f["message"] for f in ev["findings"])

    _wait(client, jobs, pid, "data", values)
    out = client.app.state.projects_root / pid / "artifacts" / "data"
    records = [json.loads(x) for s in ("train", "valid", "test") for x in (out / f"{s}.jsonl").read_text().splitlines()]
    assert len(records) == 160  # the one without an answer was skipped
    assert sum(json.loads((out / "dataset.json").read_text())["splits"].values()) == 160
    two = next(r for r in records if len(r["messages"]) == 4)
    assert two["user"] == two["messages"][0]["content"] and two["text"].count("\n") == 3
    page = client.get(f"{base}/data/query/records", params={"split": "train", "limit": 4}).json()
    assert [c["key"] for c in page["columns"]][:3] == ["user", "assistant", "turns"]
    assert {r["turns"] for r in page["rows"]} <= {1, 2}

    _wait(client, jobs, pid, "tokenizer", {"algorithm": "bpe", "vocab_size": 120})
    client.put(f"{base}/embeddings", json={"values": {"d_model": 32, "max_seq_len": 32}})
    _wait(client, jobs, pid, "architecture", {"n_layers": 1, "n_heads": 2})
    _wait(client, jobs, pid, "training", {"steps": 30, "batch_size": 4, "device": "cpu"})
    tf_dir = client.app.state.projects_root / pid / "artifacts" / ".tokens"
    assert tf_dir.is_dir()


def test_a_record_ends_with_its_end_of_text(tmp_path):
    tok, _ = _tokenizer(tmp_path)
    msgs = [_msg("user", "the cat?"), _msg("assistant", "the cat says.")]
    ids, _ = encode_record(tok, {"user": "the cat?", "assistant": "the cat says.", "messages": msgs})
    assert ids[-1] == tok.ids[END] and tok.ids[EOS] not in ids


def test_questions_and_conversations_in_one_upload_are_named(app):  # noqa: F811
    client, _ = app
    pid = new_project(client)
    single = "\n".join(json.dumps({"user": f"q {i}", "assistant": f"a {i}"}) for i in range(20))
    multi = "\n".join(json.dumps({"messages": [_msg("user", "q"), _msg("assistant", "a")]}) for _ in range(20))
    files = [upload(client, pid, "single.jsonl", single), upload(client, pid, "multi.jsonl", multi)]
    values = {"source": "upload", "files": files, "shape": "conversations"}
    for _ in range(200):  # the files are read in the background first; until then there are no findings
        ev = client.post(f"/api/projects/{pid}/steps/data/evaluate", json={"values": values}).json()
        if not ev.get("reading"):
            break
        time.sleep(0.05)
    assert any(f["level"] == "warning" and "Only the questions with answers are used" in f["message"]
               for f in ev["findings"])
