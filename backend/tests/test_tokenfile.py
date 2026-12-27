import json

import numpy as np

from heimgeist.core import tokenfile
from heimgeist.core.data.splits import copy_sample, line_starts, sample_texts
from heimgeist.core.tokenizers import Normalizer, TrainOptions, train, word_counts
from heimgeist.core.tokenizers.model import EOS
from heimgeist.core.training import make_stream

TEXTS = [f"Record {i}: the cat sat on mat number {i % 7}." + " extra" * (i % 5) for i in range(400)]


def _write(path, texts):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps({"text": t}) + "\n" for t in texts), encoding="utf-8")
    return path


def _tokenizer(tmp_path):
    tok = train(word_counts(TEXTS, Normalizer()), TrainOptions(algorithm="bpe", vocab_size=120))
    tok.save(tmp_path / "tok.json")
    return tok, tmp_path / "tok.json"


def test_encoded_split_is_the_training_stream(tmp_path):
    split = _write(tmp_path / "out" / "data" / "train.jsonl", TEXTS)
    tok, tok_path = _tokenizer(tmp_path)
    tf = tokenfile.encoded(split, tok_path, tmp_path / "out" / ".tokens")
    expected = make_stream(TEXTS, tok.encode, tok.ids[EOS]).ids
    assert np.array_equal(np.asarray(tf.ids, dtype=np.int64), expected)
    assert tf.records == len(TEXTS)
    assert tf.lengths.tolist() == [len(tok.encode(t)) for t in TEXTS]
    assert tf.chars == sum(len(t) for t in TEXTS)
    assert tf.usage.sum() == sum(tf.lengths)
    assert tf.ids.dtype == np.uint16


def test_parallel_parts_give_the_same_tokens(tmp_path, monkeypatch):
    split = _write(tmp_path / "out" / "data" / "train.jsonl", TEXTS)
    _, tok_path = _tokenizer(tmp_path)
    whole = np.array(tokenfile.encoded(split, tok_path, tmp_path / "a").ids)
    monkeypatch.setattr(tokenfile, "PARALLEL_FROM", 0)
    monkeypatch.setattr(tokenfile, "CHUNK_BYTES", 2_000)  # many parts, cut inside lines
    parts = tokenfile.encoded(split, tok_path, tmp_path / "b")
    assert np.array_equal(whole, np.array(parts.ids))
    assert parts.records == len(TEXTS)


def test_encoding_is_kept_until_the_split_or_tokenizer_changes(tmp_path):
    root = tmp_path / "out" / ".tokens"
    split = _write(tmp_path / "out" / "data" / "train.jsonl", TEXTS)
    _, tok_path = _tokenizer(tmp_path)
    tokenfile.encoded(split, tok_path, root)
    first = sorted(p.name for p in root.iterdir())
    assert len(first) == 2 and all(n.startswith("data-train.") for n in first)
    tokenfile.encoded(split, tok_path, root)
    assert sorted(p.name for p in root.iterdir()) == first
    _write(split, TEXTS[:100])
    tf = tokenfile.encoded(split, tok_path, root)
    assert tf.records == 100
    second = sorted(p.name for p in root.iterdir())
    assert len(second) == 2 and second != first  # the old encoding is gone


def test_sample_texts_and_copy_sample(tmp_path):
    split = _write(tmp_path / "train.jsonl", TEXTS)
    assert sample_texts(split) == TEXTS
    some = sample_texts(split, max_records=50, seed=1)
    assert len(some) == 50 and some == [t for t in TEXTS if t in set(some)]  # file order
    assert sample_texts(split, max_records=50, seed=1) == some
    assert len(sample_texts(split, max_chars=1_000)) < 30
    copy_sample(split, tmp_path / "whole.jsonl", 10)  # small files are copied whole
    assert (tmp_path / "whole.jsonl").read_bytes() == split.read_bytes()
    big = _write(tmp_path / "big.jsonl", TEXTS * 60)
    copy_sample(big, tmp_path / "part.jsonl", 200_000)
    size = (tmp_path / "part.jsonl").stat().st_size
    assert 150_000 < size <= 200_000
    lines = (tmp_path / "part.jsonl").read_text().splitlines()
    assert all(json.loads(x)["text"] in TEXTS for x in lines)
    assert len(line_starts(tmp_path / "part.jsonl")) == len(lines)
