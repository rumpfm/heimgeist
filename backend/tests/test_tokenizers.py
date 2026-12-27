import json
from collections import Counter

import pytest
from test_data import app, new_project, upload  # noqa: F401  (app is a fixture)

from heimgeist.core.tokenizers import (
    ASSISTANT,
    END,
    SPECIALS,
    USER,
    Normalizer,
    Tokenizer,
    TrainOptions,
    pretokenize,
    train,
    word_counts,
)
from heimgeist.core.tokenizers.text import restore_spaces
from heimgeist.steps.tokenizer import TokenizerConfig, _vocab_advice, rules_of_thumb, suggested_vocab

CORPUS = [
    "The cat sat on the mat.",
    "The dog sat on the log.",
    "A cat and a dog met on the mat.",
    "The other cat sat there, then the dog sat there too.",
    "Cats and dogs are not the same, but they sit on mats.",
] * 20
UNSEEN = "The cats sat together; 42 dogs watched."
ALGOS = ["char", "word", "bpe", "byte_bpe", "wordpiece", "unigram"]


def counts(texts=CORPUS, norm=Normalizer()):
    return word_counts(texts, norm)


# ---- pre-tokenisation ---------------------------------------------------------------------------


def test_pretokenize_marks_spaces_and_is_lossless():
    text = "Hello  world,\nit's 2024!"
    pieces = pretokenize(text)
    assert pieces == ["Hello", "▁", "▁world", ",", "\n", "it", "'", "s", "▁2", "0", "2", "4", "!"]
    assert restore_spaces("".join(pieces)) == text


def test_normalizer():
    assert Normalizer(lowercase=True)("Ü") == "ü"
    assert Normalizer(unicode_form="nfc")("ü") == "ü"
    assert Normalizer(unicode_form="nfkc")("ﬁ") == "fi"


# ---- every algorithm ----------------------------------------------------------------------------


@pytest.mark.parametrize("algo", ALGOS)
def test_roundtrip_specials_and_size(algo):
    size = 400 if algo == "byte_bpe" else 120  # byte-level needs 256 byte tokens first
    tok = train(counts(), TrainOptions(algo, vocab_size=size, min_frequency=1))
    assert tok.vocab[: len(SPECIALS)] == SPECIALS
    assert tok.size <= size or algo == "char"
    assert len(set(tok.vocab)) == tok.size
    for text in CORPUS[:5]:
        assert tok.decode(tok.encode(text)) == text
    if algo != "word":
        ids = tok.encode(UNSEEN)
        assert tok.unk_id not in ids or algo in ("char", "bpe", "wordpiece", "unigram")
    # Saving and loading gives the same tokenizer.
    again = Tokenizer.from_json(tok.to_json())
    assert again.encode(UNSEEN) == tok.encode(UNSEEN)


@pytest.mark.parametrize("algo", ALGOS)
def test_typed_conversation_markers_stay_text(algo):
    # Even when the training text is full of them, typed markers are cut into ordinary pieces: only
    # Heimgeist inserts the special tokens.
    typed = "<|user|>Name a colour.<|assistant|>Green.<|end|>"
    c = counts()
    c.update(word_counts([typed] * 50, Normalizer()))
    tok = train(c, TrainOptions(algo, vocab_size=400 if algo == "byte_bpe" else 150, min_frequency=1))
    assert tok.has_conversation_tokens and tok.n_specials == len(SPECIALS)
    markers = {tok.ids[m] for m in (USER, ASSISTANT, END)}
    assert not markers & set(tok.encode(typed))
    assert tok.decode(tok.encode(typed)) == typed


def test_tokenizer_from_before_the_conversation_markers():
    old = Tokenizer("char", Normalizer(), ["<pad>", "<unk>", "<bos>", "<eos>", "a", "b"])
    assert old.n_specials == 4 and not old.has_conversation_tokens
    assert old.to_json()["specials"] == ["<pad>", "<unk>", "<bos>", "<eos>"]
    assert old.decode(old.encode("ab")) == "ab"


def test_subwords_are_shorter_than_characters():
    c = counts()
    lengths = {
        a: len(train(c, TrainOptions(a, 400 if a == "byte_bpe" else 150, 1)).encode(" ".join(CORPUS[:5])))
        for a in ALGOS
    }
    for a in ("bpe", "byte_bpe", "wordpiece", "unigram"):
        assert lengths[a] < lengths["char"] / 2, (a, lengths)


def test_bpe_merges_most_frequent_pair_first():
    words = Counter({"aaab": 10, "ab": 3, "bc": 2})
    tok = train(words, TrainOptions("bpe", vocab_size=len(SPECIALS) + 3 + 1, min_frequency=1))
    # pairs: aa 20, ab 13, bc 2  -> "aa" is learned first
    assert tok.merges[0] == ("a", "a")
    assert tok.tokenize("aaab") == ["aa", "a", "b"]


def test_byte_bpe_never_unknown():
    tok = train(counts(), TrainOptions("byte_bpe", 300, 1))
    text = "Grüße 🙂 你好"
    ids = tok.encode(text)
    assert tok.unk_id not in ids
    assert tok.decode(ids) == text


def test_char_level_unknown_character():
    tok = train(counts(), TrainOptions("char", 0, 1))
    ids = tok.encode("cat 🙂")
    assert ids.count(tok.unk_id) == 1


def test_wordpiece_continuation_and_unknown_word():
    tok = train(counts(), TrainOptions("wordpiece", 200, 1))
    pieces = tok.tokenize("The cats")
    assert all(p.startswith("##") for p in pieces[1:] if not p.startswith("▁")), pieces
    assert tok.tokenize("catß") == ["<unk>"]  # a word with an unknown letter is unknown as a whole


def test_unigram_prefers_whole_frequent_words():
    tok = train(counts(), TrainOptions("unigram", 200, 1))
    assert "▁the" in tok.tokenize("on the mat")
    assert all(v <= 0 for v in tok.scores.values())


def test_min_frequency_drops_rare_characters():
    c = counts(CORPUS + ["Zebra!"])
    tok = train(c, TrainOptions("bpe", 200, min_frequency=2))
    assert "Z" not in tok.ids
    assert tok.unk_id in tok.encode("Zoo")


# ---- the step through the API -------------------------------------------------------------------


def _jsonl(lines):
    return "\n".join(json.dumps({"text": line}) for line in lines)


def _prepare(client, jobs, lines):
    pid = new_project(client)
    name = upload(client, pid, "corpus.jsonl", _jsonl(lines))
    r = client.post(f"/api/projects/{pid}/steps/data/run", json={"values": {"source": "upload", "files": [name]}})
    assert jobs.wait(r.json()["id"]).status == "done"
    return pid


def test_tokenizer_requires_prepared_data(app):  # noqa: F811
    client, _ = app
    pid = new_project(client)
    ev = client.get(f"/api/projects/{pid}/steps/tokenizer").json()
    assert any(f["level"] == "error" and "Prepare the dataset" in f["message"] for f in ev["findings"])
    r = client.post(f"/api/projects/{pid}/steps/tokenizer/run", json={"values": {}})
    assert r.status_code == 409


def test_tokenizer_step_end_to_end(app):  # noqa: F811
    client, jobs = app
    lines = [f"{s} Number {i}." for i, s in enumerate(CORPUS * 3)]
    pid = _prepare(client, jobs, lines)

    ev = client.post(f"/api/projects/{pid}/steps/tokenizer/evaluate",
                     json={"values": {"algorithm": "word", "vocab_size": 100}}).json()
    assert any("become <unk>" in f["message"] for f in ev["findings"])
    glance = {m["key"]: m for m in ev["metrics"]}
    total = glance["pieces"]["value"]
    assert glance["pieces"]["formula"].endswith(f"= {total:,}") and f"{total:,}" not in glance["pieces"]["help"]
    assert glance["types"]["value"] <= total

    values = {"algorithm": "bpe", "vocab_size": 300}
    r = client.post(f"/api/projects/{pid}/steps/tokenizer/run", json={"values": values})
    assert r.status_code == 202, r.text
    job = jobs.wait(r.json()["id"])
    assert job.status == "done", job.error
    ev = client.get(f"/api/projects/{pid}/steps/tokenizer").json()
    assert ev["run"]["status"] == "fresh"
    types = [p["type"] for p in ev["report"]]
    assert types == ["metrics", "playground", "table", "histograms", "learned", "records"]
    tiles = {i["label"]: i for i in ev["report"][0]["data"]["items"]}
    # The count before training and the count after it use the same words and symbols.
    assert f"÷ {total:,} words and symbols" in tiles["tokens per word or symbol"]["formula"]
    table = next(p for p in ev["report"] if p["type"] == "table")["data"]
    assert [r["name"].split(" ")[0] for r in table["rows"]] == ["Single", "Whole", "Yours:"]
    assert table["note"].startswith("Yours needs")
    assert next(p for p in ev["report"] if p["type"] == "records")["title"] == "Browse the merges"

    base = f"/api/projects/{pid}/steps/tokenizer/query"
    enc = client.get(f"{base}/encode", params={"text": "The cat sat."}).json()
    assert enc["roundtrip"] and enc["n_pieces"] == 4
    assert "".join(t["text"] for t in enc["tokens"]).replace("▁", " ") == "The cat sat."
    merges = client.get(f"{base}/merges", params={"q": "cat"}).json()
    assert merges["total"] >= 1 and merges["index_label"] == "Rank"
    assert all("cat" in (r["pair"] + r["becomes"]).lower() for r in merges["rows"])
    assert [r["#"] for r in client.get(f"{base}/merges", params={"limit": 3}).json()["rows"]] == [1, 2, 3]
    ex = client.get(f"{base}/example", params={"seed": "3"}).json()
    assert "text" in ex["record"]

    # The architecture step now uses the real vocabulary size.
    arch = client.get(f"/api/projects/{pid}/steps/architecture").json()
    assert arch["metrics"]

    # Changing the data makes the tokenizer stale.
    r = client.post(f"/api/projects/{pid}/steps/data/run",
                    json={"values": {"source": "upload", "files": ["corpus.jsonl"], "seed": 7}})
    assert jobs.wait(r.json()["id"]).status == "done"
    ev = client.get(f"/api/projects/{pid}/steps/tokenizer").json()
    assert ev["run"]["status"] == "stale" and "Dataset" in ev["run"]["reason"]


def test_suggested_vocab_follows_amount_and_variety_of_text() -> None:
    assert suggested_vocab(100_000, 50_000) == 1_000  # at most one token per 100 words
    assert suggested_vocab(3_300_000, 200_000) == 8_000
    # Plenty of text but few different words.
    assert suggested_vocab(3_300_000, 2_625) == 2_000
    assert suggested_vocab(3_300_000, 80) == 500
    assert suggested_vocab(3_300_000, 80, "byte_bpe") == 1_000


def test_rules_of_thumb_warn_on_text_and_results() -> None:
    def stats(tokens: int, unk: int = 0, usage: int = 100) -> dict:
        train_ = {"tokens": tokens, "pieces": 1_000_000}
        return {"per_field": {"text": {"train": train_, "valid": {"tokens": 1000, "unk": unk}}},
                "usage": {"shared": [usage] * 50}}

    def warn(algorithm: str, types: int, st: dict | None, vocab: int = 2_000) -> str:
        cfg = TokenizerConfig(algorithm=algorithm, vocab_size=vocab)
        return " | ".join(f.message for f in rules_of_thumb(cfg, {"pieces": 1_000_000, "types": types}, st))

    assert warn("bpe", 40_000, stats(1_300_000)) == ""
    assert "very repetitive" in warn("bpe", 2_000, None)
    assert "1.03 tokens per word or symbol" in warn("bpe", 2_000, stats(1_030_000))
    assert "small pieces" in warn("bpe", 40_000, stats(2_400_000))
    assert "small pieces" not in warn("byte_bpe", 40_000, stats(2_400_000))
    assert "unknown" in warn("word", 40_000, stats(1_000_000, unk=80))
    assert "unknown" not in warn("word", 40_000, stats(1_000_000, unk=30))
    assert "fewer than 10 times" in warn("bpe", 40_000, stats(1_300_000, usage=3))
    assert "at most about 10,000" in warn("bpe", 40_000, None, vocab=16_000)


def test_vocab_advice_does_not_contradict_itself() -> None:
    def advice(vocab: int, types: int, pieces: int = 2_000_000, usage: int | None = None):
        cfg = TokenizerConfig(algorithm="bpe", vocab_size=vocab)
        stats = None if usage is None else {"per_field": {}, "usage": {"shared": [usage] * 50}}
        return _vocab_advice(cfg, {"pieces": pieces, "types": types}, stats)

    # Little variety: the size is an upper limit, so a smaller choice is left alone.
    assert advice(800, 1_235) is None
    assert advice(8_000, 1_235).value == 1_000
    assert advice(8_000, 1_235).reason.startswith("Smaller")
    assert advice(100, 1_235).value == 1_000
    # Enough variety: a larger size is suggested, unless training left many tokens unused.
    assert advice(800, 50_000).reason.startswith("Larger")
    assert advice(800, 50_000, usage=3) is None
    # Whatever is suggested stays within the limit that the warning names.
    for pieces in (10_000, 100_000, 900_000, 30_000_000):
        value = suggested_vocab(pieces, pieces)
        cfg = TokenizerConfig(algorithm="bpe", vocab_size=value)
        messages = [f.message for f in rules_of_thumb(cfg, {"pieces": pieces, "types": pieces}, None)]
        assert not any("at most about" in m for m in messages)
