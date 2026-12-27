"""Step 2 for text tasks: learn a tokenizer on the prepared training text and show what it does."""

from __future__ import annotations

import json
import math
import random
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import numpy as np

from heimgeist.core.data.splits import line_starts, read_records, sample_texts
from heimgeist.core.data.stats import auto_histogram, length_histogram
from heimgeist.core.progress import scaled
from heimgeist.core.tokenfile import TOKENS_DIR, encoded
from heimgeist.core.tokenizers import SPECIALS, Normalizer, Tokenizer, TrainOptions, train, word_counts
from heimgeist.core.tokenizers.model import CHAR_TO_BYTE, CONT, vocab_parts
from heimgeist.core.tokenizers.text import SPACE, char_counts, pretokenize, show_token
from heimgeist.steps import tokenizer_help as text
from heimgeist.steps.base import (
    Finding,
    Metric,
    Panel,
    Recommendation,
    RunContext,
    Step,
    StepConfig,
    StepContext,
    StepNotReady,
    Substep,
    param,
)

USES_VOCAB_SIZE = ["bpe", "byte_bpe", "wordpiece", "unigram", "word"]
SUBWORD = ["bpe", "byte_bpe", "wordpiece", "unigram"]
ALGORITHMS = {
    "char": "Characters",
    "word": "Words",
    "bpe": "BPE",
    "byte_bpe": "Byte-level BPE",
    "wordpiece": "WordPiece",
    "unigram": "Unigram",
}
MANIFEST = "tokenizer.json"
BYTE_MIN_VOCAB = 256 + len(SPECIALS)
# Rules of thumb behind the warnings.
REPEATS_PER_DIFFERENT = 300  # ordinary text repeats each different word far less often than this on average
WHOLE_WORDS = 1.1  # tokens per word: below this a subword tokenizer hardly cuts anything
MIN_USES_PER_TOKEN = 100  # training words and symbols per token of the vocabulary


class TokenizerConfig(StepConfig):
    algorithm: Literal["char", "word", "bpe", "byte_bpe", "wordpiece", "unigram"] = param(
        "bpe",
        label="Algorithm",
        help=text.ALGORITHM,
        group="Algorithm",
    )
    vocab_size: int = param(
        10_000,
        label="Vocabulary size",
        help=text.VOCAB_SIZE,
        group="Algorithm",
        visible_if={"algorithm": USES_VOCAB_SIZE},
        ge=100,
        le=128_000,
    )
    min_frequency: int = param(
        2,
        label="Minimum frequency",
        help=text.MIN_FREQUENCY,
        group="Algorithm",
        advanced=True,
        visible_if={"algorithm": ["char", "word", "bpe", "wordpiece", "unigram"]},
        ge=1,
        le=1000,
    )
    lowercase: bool = param(
        False,
        label="Lowercase",
        help=text.LOWERCASE,
        group="Normalisation",
    )
    unicode_normalization: Literal["none", "nfc", "nfkc"] = param(
        "nfc",
        label="Unicode normalisation",
        help=text.UNICODE,
        group="Normalisation",
        advanced=True,
    )


def _smallest_vocab(algorithm: str) -> int:
    """Below this, a vocabulary is not worth suggesting, however little text there is."""
    return 1_000 if algorithm == "byte_bpe" else 500


def _vocab_ceiling(running_words: int, algorithm: str) -> int:
    """The most tokens for which the amount of text is enough."""
    return max(running_words // MIN_USES_PER_TOKEN, _smallest_vocab(algorithm))


def suggested_vocab(running_words: int, different_words: int, algorithm: str = "bpe") -> int:
    """Rule of thumb by the amount of text, halved until it is within both limits: enough text per token,
    and no more tokens than the text has different words."""
    size = 32_000
    for limit, smaller in ((300_000, 2_000), (1_000_000, 4_000), (5_000_000, 8_000), (20_000_000, 16_000)):
        if running_words < limit:
            size = smaller
            break
    floor = _smallest_vocab(algorithm)
    limit = max(floor, min(different_words, _vocab_ceiling(running_words, algorithm)))
    while size > limit:
        size //= 2
    return max(size, floor)


def _rare_tokens(stats: dict[str, Any] | None, algorithm: str) -> tuple[int, int] | None:
    """(rarely used, all) learned tokens, if so many are rarely used that a smaller vocabulary would do.
    Byte-level BPE always has byte tokens that a text never needs, so unused ones say nothing there."""
    if not stats or algorithm not in SUBWORD or algorithm == "byte_bpe":
        return None
    skip = stats.get("n_specials", 4)  # stats written before the conversation markers have no count: 4
    used = [n for counts in stats["usage"].values() for n in counts[skip:]]
    rare = sum(n < 10 for n in used)
    return (rare, len(used)) if used and rare / len(used) > 0.1 else None


def _tokens_per_word(stats: dict[str, Any] | None, algorithm: str) -> float | None:
    """Training tokens per word or symbol of a subword tokenizer."""
    results = [r["train"] for r in stats["per_field"].values()] if stats else []
    if algorithm not in SUBWORD or not results or not all(r.get("pieces") for r in results):
        return None
    return sum(r["tokens"] for r in results) / sum(r["pieces"] for r in results)


def _split_limit(algorithm: str) -> float:
    return 2.5 if algorithm == "byte_bpe" else 2.0


def _vocab_advice(cfg: TokenizerConfig, counts: dict[str, Any], stats: dict[str, Any] | None) -> Recommendation | None:
    """The suggested vocabulary size, only where it agrees with the limits and with what training showed."""
    n, types, algo, current = counts["pieces"], counts["types"], cfg.algorithm, cfg.vocab_size
    value = suggested_vocab(n, types, algo)
    # The text's variety caps the size: then the value is an upper limit, not something to aim for.
    capped = types < _vocab_ceiling(n, algo) and value < suggested_vocab(n, n, algo)
    ratio = _tokens_per_word(stats, algo)
    if current < value:
        if _rare_tokens(stats, algo) or (capped and current >= _smallest_vocab(algo)):
            return None
        reason = f"Larger: {n:,} words and symbols are enough for {value:,} tokens, so more words stay whole."
    elif current > value:
        if ratio is not None and ratio > _split_limit(algo):
            return None
        reason = (
            f"Smaller: the text has only {types:,} different words and symbols, so more tokens have little to learn."
            if capped
            else f"Smaller: with {n:,} words and symbols, each token is then seen often enough to be learned."
        )
    else:
        reason = f"Fits a text of {n:,} words and symbols with {types:,} different ones."
    return Recommendation(param="vocab_size", value=value, reason=reason)


def rules_of_thumb(cfg: TokenizerConfig, counts: dict[str, Any], stats: dict[str, Any] | None) -> list[Finding]:
    """Warnings from experience: about the text itself, and about what training made of it. ``stats`` are the
    results of a finished training with the current settings. The limits are explained in tokenizer_help."""
    out: list[Finding] = []
    pieces, types, algo = counts["pieces"], counts["types"], cfg.algorithm
    ratio = _tokens_per_word(stats, algo)

    repetitive = pieces >= 100_000 and pieces / max(1, types) > REPEATS_PER_DIFFERENT
    if repetitive:
        msg = (
            f"Your text is very repetitive: only {types:,} different words and symbols among {pieces:,}. "
            "Ordinary text of this size has many times more. The model can look good in evaluation and still "
            "fail on new sentences. More varied text helps more than any setting here."
        )
        if ratio is not None and ratio < WHOLE_WORDS:
            msg += (
                f" It is also why {ALGORITHMS[algo]} gives {ratio:.2f} tokens per word or symbol: "
                "nearly every word got a token of its own."
            )
        out.append(Finding(level="warning", message=msg))
    elif ratio is not None and ratio < WHOLE_WORDS:
        out.append(
            Finding(
                level="info",
                message=f"{ratio:.2f} tokens per word or symbol: nearly every word got a token of its own, "
                "so this works almost like a word tokenizer. A smaller vocabulary would share more "
                "pieces between words.",
                params=["vocab_size"],
            )
        )
    split_limit = _split_limit(algo)
    if ratio is not None and ratio > split_limit:
        advice = (
            "Try a larger vocabulary."
            if cfg.vocab_size < suggested_vocab(pieces, types, algo)
            else "More training text would allow a larger vocabulary."
        )
        out.append(
            Finding(
                level="warning",
                message=f"{ratio:.2f} tokens per word or symbol: words are cut into many small pieces "
                f"(more than about {split_limit} is a lot), so the model sees little text at once. {advice}",
                params=["vocab_size"],
            )
        )

    ceiling = _vocab_ceiling(pieces, algo)
    if algo in USES_VOCAB_SIZE and cfg.vocab_size > ceiling:
        out.append(
            Finding(
                level="warning",
                message=f"{cfg.vocab_size:,} tokens is a lot for {pieces:,} words and symbols: many tokens will "
                f"be seen too rarely to be learned. Rule of thumb: at most about {ceiling:,}.",
                params=["vocab_size"],
                fix={"vocab_size": suggested_vocab(pieces, types, algo)},
            )
        )

    if not stats:
        return out
    valid = [r["valid"] for r in stats["per_field"].values()]
    unknown = sum(v["unk"] for v in valid) / max(1, sum(v["tokens"] for v in valid))
    if algo == "word" and unknown > 0.05:
        out.append(
            Finding(
                level="warning",
                message=f"{unknown:.1%} of the validation text is unknown to your word tokenizer (more than 5% "
                "is a lot). Use a larger vocabulary, or BPE.",
                params=["algorithm", "vocab_size"],
                fix={"algorithm": "bpe"},
            )
        )
    elif algo != "word" and unknown > 0.01:
        out.append(
            Finding(
                level="warning",
                message=f"{unknown:.1%} of the validation tokens are unknown (more than 1% is a lot for this "
                "algorithm). Lower the minimum frequency, or use byte-level BPE.",
                params=["min_frequency", "algorithm"],
                fix={"algorithm": "byte_bpe"},
            )
        )
    if found := _rare_tokens(stats, algo):
        rare, total = found
        out.append(
            Finding(
                level="tip",
                message=f"{rare:,} of {total:,} tokens ({rare / total:.0%}) are used fewer than 10 times: the model "
                "learns almost nothing about them. A smaller vocabulary would lose little.",
                params=["vocab_size"],
            )
        )
    return out


def _results(ctx: StepContext, cfg: TokenizerConfig) -> dict[str, Any] | None:
    """What training measured, if it was run with the current settings on the current data."""
    d = ctx.output("tokenizer")
    if d is None or ctx.output_outdated("tokenizer") or not (d / "stats.json").is_file():
        return None
    st = json.loads((d / "stats.json").read_text())
    return st if st["algorithm"] == cfg.algorithm else None


def _groups(fields: list[str]) -> list[dict[str, Any]]:
    """Which tokenizers to train: one, shared by all fields of the prepared data."""
    return [{"id": "shared", "label": "Shared", "fields": fields}]


def _data_stats(ctx: StepContext) -> dict[str, Any] | None:
    d = ctx.output("data")
    if d is None or not (d / "stats.json").is_file():
        return None
    st = json.loads((d / "stats.json").read_text())
    return st


LEARN_SAMPLE_CHARS = 200_000_000  # the tokenizer learns from a random sample of this much training text
LIVE_SAMPLE_CHARS = 20_000_000  # the page's estimates come from a smaller one, so they appear quickly
VALID_SAMPLE_RECORDS = 5_000  # validation records the tokenizer is measured on


def _counts(ctx: StepContext, cfg: TokenizerConfig) -> dict[str, Any] | None:
    """The training text cut exactly as the tokenizer cuts it before learning: how many records, pieces,
    different pieces and characters. Large texts are estimated from a random sample."""
    d = ctx.output("data")
    if d is None or not (d / "train.jsonl").is_file():
        return None
    path = d / "train.jsonl"
    st = _data_stats(ctx)
    total = ((st or {}).get("words") or {}).get("characters")
    return _count_file(path, _mtime(path), cfg.lowercase, cfg.unicode_normalization, total)


@lru_cache(maxsize=8)
def _count_file(path: Path, _version: int, lowercase: bool, form: str, total_chars: int | None) -> dict[str, Any]:
    norm = Normalizer(lowercase, form)  # type: ignore[arg-type]
    records = len(line_starts(path))
    texts = sample_texts(path, max_chars=LIVE_SAMPLE_CHARS)
    words = word_counts(texts, norm)
    seen = sum(map(len, texts)) or 1
    sampled = len(texts) < records
    total = total_chars or seen
    # Pieces of the whole text; characters as often as the tokenizer will see them in what it learns from.
    whole = total / seen if sampled else 1.0
    learn = min(total, LEARN_SAMPLE_CHARS) / seen if sampled else 1.0
    return {
        "records": records,
        "pieces": round(sum(words.values()) * whole),
        "types": len(words),
        "chars": Counter({c: max(1, round(n * learn)) for c, n in char_counts(words).items()}),
        "sample_chars": seen if sampled else None,
    }


def _coverage_at(points: list[dict[str, float]], vocab: int) -> float:
    """Interpolate the share of running words covered by the `vocab` most frequent words (log scale)."""
    prev = {"vocab": 0, "coverage": 0.0}
    for p in points:
        if p["vocab"] >= vocab:
            if prev["vocab"] <= 0:
                return p["coverage"] * vocab / p["vocab"]
            t = (math.log(vocab) - math.log(prev["vocab"])) / (math.log(p["vocab"]) - math.log(prev["vocab"]))
            return prev["coverage"] + t * (p["coverage"] - prev["coverage"])
        prev = p
    return 1.0


def trained_vocab_sizes(ctx: StepContext) -> dict[str, int] | None:
    """Actual vocabulary sizes of the trained tokenizer(s), if they match the current settings."""
    d = ctx.output("tokenizer")
    if d is None or ctx.output_outdated("tokenizer") or not (d / MANIFEST).is_file():
        return None
    m = json.loads((d / MANIFEST).read_text())
    return {gid: t["vocab_size"] for gid, t in m["tokenizers"].items()}


class TokenizerStep(Step):
    id = "tokenizer"
    kinds = ("scratch",)
    title = "Tokenizer"
    milestone = "M2"
    runnable = True
    run_label = "Train tokenizer"
    rerun_label = "Update tokenizer"
    summary_page = True
    summary = (
        "Neural networks work on numbers, not text. The tokenizer decides which units of text "
        "(characters, words or subwords) become the model's vocabulary, and turns every text into a "
        "sequence of token ids."
    )
    Config = TokenizerConfig

    def substeps(self, task: str) -> list[Substep]:
        return [
            Substep(
                id="normalisation",
                title="Normalisation",
                summary="Before the text is cut into tokens, decide which differences between characters matter: "
                "upper and lower case, and different ways of writing the same character.",
                help=text.NORMALISATION,
                groups=["Normalisation"],
            ),
            Substep(
                id="algorithm",
                title="Algorithm & vocabulary",
                summary="Choose how text is cut into tokens and how many different tokens the model may know.",
                groups=["Algorithm"],
            ),
            Substep(
                id="train",
                title="Train",
                summary="Learn the vocabulary from the training text, then try it on your own sentences.",
                final=True,
            ),
        ]

    def substep_blocked(self, substep_id: str, cfg: TokenizerConfig, ctx: StepContext) -> str | None:
        if substep_id == "normalisation" and _data_stats(ctx) is None:
            return "Prepare the dataset in step 1 first: the tokenizer learns from it."
        return None

    # ---- live checks -------------------------------------------------------------------------------

    def check(self, cfg: TokenizerConfig, ctx: StepContext) -> list[Finding]:
        out: list[Finding] = []
        st = _data_stats(ctx)
        if st is None:
            out.append(
                Finding(
                    level="error",
                    message="The tokenizer learns from the prepared training data. Prepare the dataset in "
                    "step 1 first.",
                )
            )
        elif ctx.output_outdated("data"):
            out.append(
                Finding(
                    level="warning",
                    message="The dataset settings changed since the data was prepared. The tokenizer would "
                    "learn from the old data: prepare the dataset again first.",
                )
            )
        if cfg.algorithm == "word":
            if st:
                unk = max(1 - _coverage_at(st["languages"][f]["coverage"], cfg.vocab_size) for f in st["fields"])
                msg = (
                    f"With {cfg.vocab_size:,} words, about {unk:.1%} of the running words in the training data "
                    "are not in the vocabulary and become <unk>: the model can neither read nor write them. "
                    "Subword tokenizers avoid this."
                )
            else:
                msg = (
                    "Word-level tokenizers cannot represent unseen words: rare words, names and compounds "
                    "become <unk>."
                )
            out.append(Finding(level="warning", message=msg, params=["algorithm"], fix={"algorithm": "bpe"}))
        if cfg.algorithm == "byte_bpe" and cfg.vocab_size < BYTE_MIN_VOCAB + 100:
            out.append(
                Finding(
                    level="error" if cfg.vocab_size <= BYTE_MIN_VOCAB else "warning",
                    message=f"Byte-level BPE starts with one token per byte value: {BYTE_MIN_VOCAB - len(SPECIALS)} "
                    f"bytes plus {len(SPECIALS)} special tokens = {BYTE_MIN_VOCAB}. Only tokens above that are "
                    "learned pieces.",
                    params=["vocab_size"],
                    fix={"vocab_size": 1_000},
                )
            )
        if cfg.algorithm == "char":
            out.append(
                Finding(
                    level="info",
                    message="Character sequences are about 5 times longer than subword sequences: training is "
                    "slower, and attention cost grows with the square of the length. Fine for small "
                    "experiments.",
                    params=["algorithm"],
                )
            )
        counts = _counts(ctx, cfg) if st else None
        if counts:
            out += rules_of_thumb(cfg, counts, _results(ctx, cfg))
        if counts and cfg.algorithm in SUBWORD:
            types = counts["types"]
            if cfg.vocab_size > max(types, _smallest_vocab(cfg.algorithm)):
                words = counts["pieces"]
                out.append(
                    Finding(
                        level="warning",
                        message=f"The training text has only about {types:,} different words, fewer than the "
                        f"{cfg.vocab_size:,} tokens requested. Training stops early; the vocabulary will be "
                        "smaller and consist mostly of whole words.",
                        params=["vocab_size"],
                        fix={"vocab_size": suggested_vocab(words, types, cfg.algorithm)},
                    )
                )
        if cfg.lowercase:
            out.append(
                Finding(
                    level="tip",
                    message="Capitalisation carries meaning (names, sentence starts, German nouns); a lowercased "
                    "model can never write it. Usually not worth it.",
                    params=["lowercase"],
                    fix={"lowercase": False},
                )
            )
        return out

    def recommend(self, cfg: TokenizerConfig, ctx: StepContext) -> list[Recommendation]:
        recs = []
        if cfg.algorithm in ("char", "word"):  # every subword algorithm is a sound choice: suggest none over another
            recs.append(Recommendation(
                param="algorithm",
                value="bpe",
                reason="Language models use subword tokenizers: rare words are built from known pieces instead of "
                "becoming <unk>, and sequences stay several times shorter than with characters.",
            ))
        st = _data_stats(ctx)
        counts = _counts(ctx, cfg) if st and cfg.algorithm in SUBWORD else None
        if counts and (advice := _vocab_advice(cfg, counts, _results(ctx, cfg))):
            recs.append(advice)
        return recs

    def derive(self, cfg: TokenizerConfig, ctx: StepContext) -> list[Metric]:
        c = _counts(ctx, cfg)
        if not c or not c["records"]:
            return []
        records, pieces = c["records"], c["pieces"]
        out = [
            Metric(
                key="pieces",
                label="Words and symbols in the training text",
                value=pieces,
                formula=f"{records:,} training records × {pieces / records:.1f} words and symbols on average "
                f"= {pieces:,}" + (" (estimated from a random sample)" if c.get("sample_chars") else ""),
                help=text.PIECES,
            ),
            Metric(
                key="types",
                label="Different ones",
                value=c["types"],
                formula=f"each counted once, in a random sample of {c['sample_chars'] / 1e6:,.0f} million "
                "characters of the training text: the whole text has more" if c.get("sample_chars")
                else f"each counted once among the {pieces:,}",
            ),
        ]
        chars = c["chars"]
        if cfg.algorithm != "byte_bpe" and cfg.algorithm != "word":
            kept = sum(n >= cfg.min_frequency for n in chars.values())
            rare = sorted((ch for ch, n in chars.items() if n < cfg.min_frequency), key=lambda ch: chars[ch])
            listed = " ".join(show_token(ch) for ch in rare[:12])
            out.append(
                Metric(
                    key="rare",
                    label="Characters too rare for a token",
                    value=len(rare),
                    formula=f"seen fewer than {cfg.min_frequency}×: {listed}{' …' if len(rare) > 12 else ''}"
                    if rare
                    else f"all {kept:,} characters occur at least {cfg.min_frequency}×",
                )
            )
            if cfg.algorithm == "char":
                out.append(
                    Metric(
                        key="vocab",
                        label="Expected vocabulary",
                        value=kept + len(SPECIALS),
                        formula=f"{kept:,} characters + {len(SPECIALS)} special tokens",
                    )
                )
        emb = ctx.config("embeddings")
        if emb is not None:
            exact = cfg.algorithm in USES_VOCAB_SIZE
            vocab = cfg.vocab_size if exact else sum(n >= cfg.min_frequency for n in chars.values()) + len(SPECIALS)
            out.append(
                Metric(
                    key="embedding_params",
                    label="Embedding parameters",
                    value=vocab * emb.d_model,
                    formula=f"{vocab:,} tokens × {emb.d_model} numbers each (d_model, step 3)",
                )
            )
        return out

    # ---- work --------------------------------------------------------------------------------------

    def run(self, cfg: TokenizerConfig, rc: RunContext) -> None:
        p = rc.progress
        data_dir = rc.input_dir("data")
        if not (data_dir / "dataset.json").is_file():
            raise StepNotReady("Prepare the dataset first.")
        ds = json.loads((data_dir / "dataset.json").read_text())
        fields: list[str] = ds["fields"]
        labels: dict[str, str] = ds.get("labels", {})
        train_path, valid_path = data_dir / "train.jsonl", data_dir / "valid.jsonl"
        learn = {f: sample_texts(train_path, max_chars=LEARN_SAMPLE_CHARS, field=f) for f in fields}
        valid = {f: sample_texts(valid_path, max_records=VALID_SAMPLE_RECORDS, field=f) or learn[f][:1000]
                 for f in fields}
        norm = Normalizer(cfg.lowercase, cfg.unicode_normalization)

        p(0.02, "Counting words…")
        counts = {f: word_counts(learn[f], norm) for f in fields}
        groups = _groups(fields)
        tokenizers: dict[str, Tokenizer] = {}
        for gi, g in enumerate(groups):
            wc: Counter[str] = Counter()
            for f in g["fields"]:
                wc.update(counts[f])
            sub = scaled(p, 0.05 + 0.4 * gi / len(groups), 0.05 + 0.4 * (gi + 1) / len(groups))
            sub(0.0, f"Training {ALGORITHMS[cfg.algorithm]}" + (f" for {g['label']}…" if len(groups) > 1 else "…"))
            tok = train(wc, TrainOptions(cfg.algorithm, cfg.vocab_size, cfg.min_frequency, norm), sub)
            tok.save(rc.out_dir / f"{g['id']}.json")
            tokenizers[g["id"]] = tok
        field_tok = {f: g["id"] for g in groups for f in g["fields"]}

        # The whole training text, encoded once: training reads the same file (core/tokenfile.py).
        usage = {gid: np.zeros(t.size, dtype=np.int64) for gid, t in tokenizers.items()}
        per_field: dict[str, Any] = {}
        lengths: dict[str, np.ndarray] = {}
        for fi, f in enumerate(fields):
            tok = tokenizers[field_tok[f]]
            sub = scaled(p, 0.45 + 0.45 * fi / len(fields), 0.45 + 0.45 * (fi + 1) / len(fields))
            tf = encoded(train_path, rc.out_dir / f"{field_tok[f]}.json", rc.out_dir.parent / TOKENS_DIR, f,
                         progress=lambda x, sub=sub: sub(x, "Turning the training text into tokens…"))
            usage[field_tok[f]] += tf.usage
            lengths[f] = tf.lengths
            total = int(tf.lengths.sum())
            seen = sum(map(len, learn[f])) or 1
            pieces = sum(counts[f].values()) * (tf.chars / seen if tf.chars > seen else 1.0)
            per_field[f] = {
                "label": labels.get(f, f),
                "tokenizer": field_tok[f],
                "train": {
                    "tokens": total,
                    "unk": tf.unk,
                    "pieces": round(pieces),
                    "chars": tf.chars,
                    "mean": total / max(1, tf.records),
                    "p95": int(np.percentile(tf.lengths, 95)) if tf.records else 0,
                    "max": int(tf.lengths.max()) if tf.records else 0,
                },
                "valid": _measure(tok, valid[f], norm),
                "baselines": _baselines(counts[f], cfg, valid[f], norm),
                "learned_from": {"chars": seen, "of": tf.chars} if tf.chars > seen else None,
            }
        p(0.92, "Writing results…")
        shape = auto_histogram(np.concatenate(list(lengths.values())))
        hist = {f: length_histogram(lengths[f], shape["bin_width"], shape["overflow_from"]) for f in fields}
        manifest = {
            "algorithm": cfg.algorithm,
            "tokenizers": {
                g["id"]: {
                    "file": f"{g['id']}.json",
                    "label": g["label"],
                    "fields": g["fields"],
                    "vocab_size": tokenizers[g["id"]].size,
                }
                for g in groups
            },
            "field_tokenizer": field_tok,
            "specials": SPECIALS,
        }
        (rc.out_dir / MANIFEST).write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
        stats = {
            "algorithm": cfg.algorithm,
            "n_specials": len(SPECIALS),
            "fields": fields,
            "labels": labels,
            "groups": [{**g, "vocab_size": tokenizers[g["id"]].size} for g in groups],
            "per_field": per_field,
            "histograms": hist,
            "usage": {gid: u.tolist() for gid, u in usage.items()},
            "example": {f: valid[f][0] for f in fields if valid[f]},
        }
        (rc.out_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False))

    # ---- results -----------------------------------------------------------------------------------

    def report(self, cfg: TokenizerConfig, out_dir: Path, ctx: StepContext) -> list[Panel]:
        f = out_dir / "stats.json"
        if not f.is_file():
            return []
        st = json.loads(f.read_text())
        fields, pf, groups = st["fields"], st["per_field"], st["groups"]
        algo = ALGORITHMS[st["algorithm"]]
        multi = len(fields) > 1

        def lab(fld: str) -> str:
            return f"{pf[fld]['label']}: " if multi else ""

        meta = out_dir / "meta.json"  # the vocabulary size it was trained with, not the one set now
        trained = json.loads(meta.read_text()).get("config", {}) if meta.is_file() else {}
        wanted = int(trained.get("vocab_size") or cfg.vocab_size)
        items: list[dict[str, Any]] = []
        for g in groups:
            suffix = f" ({g['label']})" if len(groups) > 1 else ""
            item: dict[str, Any] = {"label": f"Vocabulary{suffix}", "value": g["vocab_size"]}
            formula = _vocab_formula(out_dir / f"{g['id']}.json", st["algorithm"], wanted)
            if formula:
                item["formula"] = formula
            items.append(item)
        for fld in fields:
            t, v = pf[fld]["train"], pf[fld]["valid"]
            records = round(t["tokens"] / t["mean"]) if t["mean"] else 0
            mean = {"label": f"{lab(fld)}tokens per record (mean)", "value": round(t["mean"], 1)}
            # Results from before the pieces were stored have no count to relate the tokens to.
            if t.get("pieces") and records:
                each = t["tokens"] / t["pieces"]
                items += [
                    {
                        "label": f"{lab(fld)}tokens in the training text",
                        "value": t["tokens"],
                        "formula": f"{records:,} records × {t['mean']:.1f} tokens = {t['tokens']:,}",
                    },
                    {
                        "label": f"{lab(fld)}tokens per word or symbol",
                        "value": round(each, 2),
                        "formula": f"{t['tokens']:,} tokens ÷ {t['pieces']:,} words and symbols",
                    },
                ]
                mean["formula"] = f"{t['pieces'] / records:.1f} words and symbols × {each:.2f}"
            items += [
                mean,
                {"label": f"{lab(fld)}tokens per record (95%)", "value": t["p95"]},
                {"label": f"{lab(fld)}unknown in validation", "value": f"{v['unk'] / max(1, v['tokens']):.2%}"},
            ]
        emb = ctx.config("embeddings")
        max_len = emb.max_seq_len if emb is not None else None
        marks = "▁ marks a space in front of a piece"
        if st["algorithm"] == "wordpiece":
            marks += ", ## a piece that continues a word"
        panels = [
            Panel(
                type="metrics",
                title=f"Your {algo} tokenizer",
                help="The text is first cut into words, single digits, punctuation and spaces (\"words and symbols\"). "
                "The vocabulary then cuts some of these further, so there are more tokens than words and symbols. "
                "Tokens per word or symbol: 1.0 means none was cut. "
                "Unknown: share of <unk> tokens in the validation text, which the tokenizer has never seen.",
                data={"items": items, "note": _learned_from(pf[fields[0]].get("learned_from"))},
            ),
            Panel(
                type="playground",
                title="Test Tokenizer",
                help="Tests the trained tokenizer on any text: type or paste it, or take a random record from the "
                "validation split, text the tokenizer did not learn from. Each coloured box is one token, the unit "
                "the model reads and writes; hover a token, or turn on Show ids, for the number the model actually "
                f"sees. {marks}. The counts compare tokens with words, symbols and characters; fewer tokens per word "
                "or symbol means shorter sequences for the model. Red boxes are <unk>: text the vocabulary cannot "
                "represent. If decoding the ids does not give the text back exactly, the line below the tokens "
                "says why.",
                data={
                    "fields": [
                        {"key": fld, "label": pf[fld]["label"], "tokenizer": pf[fld]["tokenizer"]} for fld in fields
                    ],
                    "example": st["example"],
                },
            ),
            Panel(
                type="table",
                title="Your tokenizer next to the two simplest ones",
                help="All three are measured on the validation text, which none of them learned from.\n\n"
                "Single characters: every character is its own token. Nothing is ever unreadable, but a record "
                "becomes very many tokens, and the model has to read long sequences.\n\n"
                "Whole words: every word is one token. Records become short, but a word that is not in the "
                "vocabulary becomes <unk> and is lost to the model.\n\n"
                "A subword tokenizer keeps common words whole and cuts rare words into known pieces, so it aims "
                "for both: few tokens per record, and almost no unreadable text. Fewer tokens is better, as long as "
                "the unreadable share stays near 0%.",
                data=_comparison(st, algo),
            ),
            Panel(
                type="histograms",
                title="Sequence lengths in tokens",
                help="How many training records have a given number of tokens. Records longer than the maximum "
                "sequence length (set in the Embeddings step) do not fit into the model in one piece and are shaded.",
                data={
                    "series": [{"key": fld, "label": pf[fld]["label"], **st["histograms"][fld]} for fld in fields],
                    "cutoff": max_len,
                    "unit": "tokens",
                    "count_label": "records",
                    "cutoff_label": "longer than the max. sequence length",
                },
            ),
        ]
        first = _first_learned(out_dir, groups[0]["id"], st["algorithm"])
        if first:
            unigram = st["algorithm"] == "unigram"
            panels.append(
                Panel(
                    type="learned",
                    title="Its most probable pieces" if unigram else "What it learned first",
                    help="The pieces with the highest probability: what Unigram considers the most useful units."
                    if unigram
                    else "The first merges, in the order they were learned: the most useful pairs of pieces in "
                    "the text.",
                    data={"items": first},
                )
            )
        if st["algorithm"] in ("bpe", "byte_bpe", "wordpiece"):
            panels.append(
                Panel(
                    type="records",
                    title="Browse the merges",
                    help="Every merge, in the order it was learned. Training starts from single "
                    + ("bytes" if st["algorithm"] == "byte_bpe" else "characters")
                    + " and repeatedly joins the pair of tokens that "
                    + ("makes the training words most likely" if st["algorithm"] == "wordpiece"
                       else "occurs most often")
                    + " into one new token. Encoding applies the merges in this order. Used in training: how often "
                    "the new token appears in the training text; the model learns little about tokens used fewer "
                    "than 10 times.",
                    data={
                        "query": "merges",
                        "split_param": "tokenizer",
                        "splits": [{"id": g["id"], "label": g["label"], "count": g["vocab_size"]} for g in groups]
                        if len(groups) > 1
                        else [],
                        "search": "Search merges…",
                    },
                )
            )
        return panels

    def query(self, name: str, params: dict[str, str], out_dir: Path) -> Any:
        manifest = json.loads((out_dir / MANIFEST).read_text())
        if name == "example":
            path = out_dir.parent / "data" / "valid.jsonl"
            starts = line_starts(path) if path.is_file() else np.zeros(0, np.int64)
            if not len(starts):
                raise ValueError("There are no validation records.")
            rng = random.Random(params.get("seed", "0"))
            return {"record": read_records(path, starts[[rng.randrange(len(starts))]])[0]}
        gid = params.get("tokenizer") or next(iter(manifest["tokenizers"]))
        if gid not in manifest["tokenizers"]:
            raise KeyError(gid)
        path = out_dir / manifest["tokenizers"][gid]["file"]
        tok = _load_tokenizer(path, _mtime(path))
        if name == "encode":
            text = params.get("text", "")[:5000]
            ids = tok.encode(text)
            decoded = tok.decode(ids)
            return {
                "tokens": [{"id": i, "text": readable_token(tok, tok.vocab[i]), "unk": i == tok.unk_id} for i in ids],
                "n_chars": len(text),
                "n_pieces": len(pretokenize(tok.normalizer(text))),
                "roundtrip": decoded == tok.normalizer(text),
                "decoded": decoded,
            }
        if name == "merges":
            st = json.loads((out_dir / "stats.json").read_text())
            return _merges_page(tok, st["usage"][gid], params)
        raise KeyError(name)


# ==== helpers =======================================================================================


def _learned_from(sample: dict[str, int] | None) -> str | None:
    if not sample:
        return None
    return (f"Learned from a random sample of {sample['chars'] / 1e6:,.0f} million of the {sample['of'] / 1e6:,.0f} "
            "million characters of training text. The numbers are measured on all of it.")


def _mtime(path: Path) -> int:
    return path.stat().st_mtime_ns if path.exists() else 0


@lru_cache(maxsize=4)
def _load_tokenizer(path: Path, _version: int) -> Tokenizer:
    return Tokenizer.load(path)


def _pct(values: list[int], q: float) -> int:
    if not values:
        return 0
    s = sorted(values)
    return s[min(len(s) - 1, int(len(s) * q))]


def _measure(tok: Tokenizer, texts: list[str], norm: Normalizer) -> dict[str, int]:
    tokens = unk = pieces = 0
    for t in texts:
        ids = tok.encode(t)
        tokens += len(ids)
        unk += ids.count(tok.unk_id)
        pieces += len(pretokenize(norm(t)))
    return {"tokens": tokens, "unk": unk, "pieces": pieces, "records": len(texts)}


def _baselines(train_counts: Counter[str], cfg: TokenizerConfig, valid: list[str], norm: Normalizer) -> dict:
    """Character- and word-level tokenizers on the same validation text, computed without training."""
    chars = {c for c, n in char_counts(train_counts).items() if n >= cfg.min_frequency}
    room = cfg.vocab_size - len(SPECIALS)
    ranked = sorted(train_counts.items(), key=lambda x: (-x[1], x[0]))
    words = {w for w, n in ranked[:room] if n >= cfg.min_frequency}
    c_tok = c_unk = w_tok = w_unk = n_pieces = 0
    for t in valid:
        s = norm(t)
        pieces = pretokenize(s)
        c_tok += len(s)
        c_unk += sum(1 for ch in s.replace(" ", SPACE) if ch not in chars)
        w_tok += len(pieces)
        w_unk += sum(1 for w in pieces if w not in words)
        n_pieces += len(pieces)
    return {
        "char": {"vocab": len(chars) + len(SPECIALS), "tokens": c_tok, "unk": c_unk, "pieces": n_pieces},
        "word": {"vocab": len(words) + len(SPECIALS), "tokens": w_tok, "unk": w_unk, "pieces": n_pieces},
        "records": len(valid),
    }


def _comparison(st: dict, algo: str) -> dict:
    fields, pf = st["fields"], st["per_field"]
    vocab = {g["id"]: g["vocab_size"] for g in st["groups"]}
    cols = [{"key": "field", "label": "Text", "numeric": False}] if len(fields) > 1 else []
    cols += [
        {"key": "name", "label": "Tokenizer", "numeric": False},
        {"key": "vocab", "label": "Different tokens", "numeric": True},
        {"key": "per_record", "label": "Tokens for an average record", "numeric": True},
        {"key": "per_piece", "label": "Tokens per word or symbol", "numeric": True},
        {"key": "unk", "label": "Unreadable text (<unk>)", "numeric": True},
    ]
    rows, notes = [], []
    for f in fields:
        b, v = pf[f]["baselines"], pf[f]["valid"]
        n = max(1, b["records"])
        mine = {**v, "vocab": vocab[pf[f]["tokenizer"]]}
        for name, d, yours in (
            ("Single characters", b["char"], False),
            (f"Whole words (the {b['word']['vocab'] - len(SPECIALS):,} most common)", b["word"], False),
            (f"Yours: {algo}", mine, True),
        ):
            rows.append(
                {
                    "field": pf[f]["label"],
                    "name": name,
                    "vocab": d["vocab"],
                    "per_record": round(d["tokens"] / n, 1),
                    "per_piece": round(d["tokens"] / d["pieces"], 2) if d.get("pieces") else "–",
                    "unk": f"{d['unk'] / max(1, d['tokens']):.2%}",
                    "highlight": yours,
                }
            )
        if mine["tokens"] and b["char"]["tokens"]:
            label = f"{pf[f]['label']}: y" if len(fields) > 1 else "Y"
            notes.append(
                f"{label}ours needs {b['char']['tokens'] / mine['tokens']:.1f}× fewer tokens than single characters, "
                f"with {mine['unk'] / max(1, mine['tokens']):.2%} unreadable text where whole words lose "
                f"{b['word']['unk'] / max(1, b['word']['tokens']):.2%}."
            )
    return {"columns": cols, "rows": rows, "note": " ".join(notes) or None}


def readable_token(tok: Tokenizer, piece: str) -> str:
    """How a token is shown: byte-level tokens as the text they encode when that is valid UTF-8."""
    if tok.algorithm == "byte_bpe" and piece not in SPECIALS:
        raw = bytes(CHAR_TO_BYTE[c] for c in piece if c in CHAR_TO_BYTE)
        try:
            return show_token(raw.decode("utf-8").replace(" ", SPACE))
        except UnicodeDecodeError:
            return "".join(f"<{b:02X}>" for b in raw)  # part of a multi-byte character
    return show_token(piece)


def _joined(tok: Tokenizer, a: str, b: str) -> str:
    return a + b[len(CONT) :] if tok.algorithm == "wordpiece" else a + b


def _merges_page(tok: Tokenizer, usage: list[int], params: dict[str, str]) -> dict[str, Any]:
    """The merges in the order they were learned: the pair, the token it becomes and how often that is used."""
    needle = params.get("q", "").strip().lower()
    offset = max(0, int(params.get("offset", 0)))
    limit = min(200, max(1, int(params.get("limit", 25))))
    rows_all = []
    for rank, (a, b) in enumerate(tok.merges, 1):
        ra, rb = readable_token(tok, a), readable_token(tok, b)
        joined = _joined(tok, a, b)
        becomes = readable_token(tok, joined)
        if needle and needle not in becomes.lower() and needle not in ra.lower() and needle not in rb.lower():
            continue
        tid = tok.ids.get(joined)
        rows_all.append((rank, ra, rb, becomes, tid))
    cols = [
        {"key": "pair", "label": "Pair", "numeric": False},
        {"key": "becomes", "label": "Becomes", "numeric": False},
        {"key": "id", "label": "Token id", "numeric": True},
        {"key": "used", "label": "Used in training", "numeric": True},
    ]
    rows = [
        {"#": rank, "pair": f"{ra} + {rb}", "becomes": becomes, "id": tid,
         "used": usage[tid] if tid is not None and tid < len(usage) else 0}
        for rank, ra, rb, becomes, tid in rows_all[offset : offset + limit]
    ]
    return {"total": len(rows_all), "columns": cols, "rows": rows, "index_label": "Rank"}


def _vocab_formula(path: Path, algorithm: str, wanted: int) -> str | None:
    """What the vocabulary is made of: the special tokens, the pieces it starts from, and what training added
    (for the BPE family one token per merge), e.g. "7 special + 256 bytes + 7,737 merges"."""
    if not path.is_file():
        return None
    tok = _load_tokenizer(path, _mtime(path))
    special, base, *learned = vocab_parts(algorithm, tok.vocab, tok.n_specials)
    parts = [f"{base['count']:,} {base['label'].lower()}"]
    if learned:
        added, merges = learned[0]["count"], len(tok.merges)
        parts.append(f"{merges:,} merges" if added == merges else f"{added:,} new from {merges:,} merges")
    formula = " + ".join([f"{special['count']} special", *parts])
    if len(tok.vocab) < wanted:
        formula += f" (of {wanted:,} set: nothing more was frequent enough)"
    return formula


def _first_learned(out_dir: Path, gid: str, algorithm: str) -> list[dict[str, Any]]:
    path = out_dir / f"{gid}.json"
    if algorithm not in SUBWORD or not path.is_file():
        return []
    tok = _load_tokenizer(path, _mtime(path))
    if algorithm == "unigram":
        pieces = [t for t in tok.vocab[tok.n_specials :] if len(t) > 1][:40]
        return [{"result": readable_token(tok, t), "detail": f"{math.exp(tok.scores[t]):.2%}"} for t in pieces]
    return [
        {"parts": [readable_token(tok, a), readable_token(tok, b)], "result": readable_token(tok, _joined(tok, a, b))}
        for a, b in tok.merges[:40]
    ]
