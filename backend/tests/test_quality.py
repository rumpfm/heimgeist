from heimgeist.core.quality import PassageIndex, copied, repetition, variety

TRAIN = [
    "the quick brown fox jumps over the lazy dog today",
    "a completely different sentence about cats and their many habits",
]


def test_passages_occur_only_word_for_word_within_one_record() -> None:
    index = PassageIndex(TRAIN, n=4)
    assert index.words == 20 and index.complete
    text = "we saw the quick brown fox jumps somewhere"
    c = copied(text, index)
    assert c.passages == 5 and c.seen == 2
    assert [text[a:b] for a, b in c.spans] == ["the quick brown fox jumps"]
    # Spelling and case count; a passage across two records does not.
    assert copied("The quick brown fox", index).seen == 0
    assert copied("lazy dog today a completely", index).seen == 0
    assert copied("short", index).passages == 0


def test_index_stops_at_the_word_limit() -> None:
    index = PassageIndex(TRAIN, n=4, max_words=15)
    assert index.texts == 1 and not index.complete


def test_repetition_and_variety() -> None:
    assert repetition(["a", "b", "c", "d", "a", "b", "c", "d"], n=4) == 1 - 4 / 5
    assert repetition(["a", "b", "c", "d", "e"], n=4) == 0.0
    assert variety([["a", "b", "a", "b"]]) == 2 / 3


def test_batch_filter_matches_single() -> None:
    import torch

    from heimgeist.core.evaluate import filter_probs, filter_probs_batch

    logits = torch.randn(3, 50, generator=torch.Generator().manual_seed(0))
    for strategy in ("greedy", "temperature", "top_k", "top_p"):
        batch = filter_probs_batch(logits, strategy, 0.8, 5, 0.7)  # type: ignore[arg-type]
        for i in range(3):
            assert torch.allclose(batch[i], filter_probs(logits[i], strategy, 0.8, 5, 0.7), atol=1e-6)  # type: ignore[arg-type]
