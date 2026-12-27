"""Dataset step: get the text in, pick the fields to learn from, clean them, split them, and describe them.

Uploaded files (JSON Lines, UTF-8) and example datasets are both read as a table: one row per line, one column
per field. Internally a field is a "column" and a line a "row"; the page says field and line. With texts, every
filled value of a ticked field is one record of its own: the values of all ticked fields, across all files, are
pooled into one list. With questions and answers, a line (or a list of messages) is one record.

Uploads are not kept in memory. Each file is read once, in the background, into an index of its records
(core/data/index.py): their lengths and text fingerprints. Counting, cleaning and splitting work on that index,
so changing a setting is quick even for millions of records; texts are read from the files only where they are
shown or written out.

A "word", wherever this step counts words, is what ``str.split()`` returns: a run of characters between
whitespace characters (space, tab, line break and the other Unicode spaces). ``WORD_EXAMPLES`` show it.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from heimgeist.core.conversation import ANSWER, MESSAGES, QUESTION, as_text, messages_text
from heimgeist.core.data import catalog as cat
from heimgeist.core.data.clean import (
    EVAL_OVERLAP_MIN_WORDS,
    CleaningResult,
    Stage,
    TextCleaning,
    clean,
    first_copies,
    groups,
    n_words,
    random_split,
    subsample,
)
from heimgeist.core.data.formats import (
    EXTENSIONS,
    FormatError,
    detect_format,
    nested_warning,
    split_from_filename,
)
from heimgeist.core.data.index import (
    BUILDS,
    SPLIT_CODES,
    SPLIT_UNKNOWN,
    Dataset,
    Reading,
    combine,
    conversations,
    from_table,
    pairs,
)
from heimgeist.core.data.preview import messages_preview, pair_preview, texts_preview
from heimgeist.core.data.splits import shuffle_lines
from heimgeist.core.data.stats import auto_histogram, language_stats
from heimgeist.core.progress import scaled
from heimgeist.steps.base import (
    Finding,
    Metric,
    Option,
    Panel,
    RunContext,
    Step,
    StepConfig,
    StepContext,
    Substep,
    param,
)

FIELD = "text"  # every prepared record is {"text": ...}
SPLIT_LABELS = {"train": "Training", "valid": "Validation", "test": "Test"}
UPLOAD = {"source": ["upload"]}
CATALOG = {"source": ["catalog"]}
TEXT_COLUMN_NAMES = ["text", "content", "body", "sentence", "document", "user", "assistant"]
SPLIT_FIELD = "split"
QUESTION_NAMES = ["user", "question", "prompt", "instruction", "input", "query"]  # first match is picked
ANSWER_NAMES = ["assistant", "answer", "response", "completion", "output", "solution"]
MESSAGES_NAMES = ["messages", "conversations", "conversation", "turns", "dialogue", "chat"]  # several turns
TEXTS, CONVERSATIONS = {"shape": ["texts"]}, {"shape": ["conversations"]}
TOP_WORDS = 25


# ==== settings ======================================================================================

# How words are counted, shown as values written in a .jsonl file and the words str.split() makes of them.
WORD_EXAMPLES = [
    ('"Hello, world!"', "Punctuation belongs to the word next to it."),
    ('"state-of-the-art, don\'t"', "Hyphens and apostrophes do not split a word."),
    ('"a - b"', "A dash with spaces around it is a word of its own."),
    ('"if x==1: print(x)"', "Code is split only at whitespace."),
    ('"one\\ttwo\\nthree"', "Tabs (\\t) and line breaks (\\n) separate like spaces."),
    ('"100\\u00a0km"', "So do the other Unicode spaces, such as the no-break space."),
    ('"a\\u200bb"', "A zero-width space is not whitespace: no split."),
    ('"🙂 ok 🙂"', "Emoji and other symbols are characters like letters."),
    ('"東京は大きい。"', "Languages written without spaces: a whole sentence is one word."),
]

# What "duplicate" means, as lines of a .jsonl file, for each kind of record.
DUPLICATE_EXAMPLES: dict[str, list[tuple[str, bool, str]]] = {
    "texts": [
        ('{"id": 1, "text": "The sun rose."}', False, "The first copy stays."),
        ('{"id": 2, "text": "The sun rose."}', True, "The same text. The id is another field: not compared."),
        ('{"id": 3, "text": "  The sun rose.\\n"}', True, "Whitespace at the start and end is removed first."),
        ('{"id": 4, "text": "The sun ros\\u0065."}', True, "\\u0065 is the letter e: escapes are decoded first."),
        ('{"id": 5, "text": "the sun rose."}', False, "Upper and lower case count."),
        ('{"id": 6, "text": "The sun  rose."}', False, "Spaces inside the text count."),
        ('{"id": 7, "text": "The sun rose. It was warm."}', False, "Containing the text is not enough."),
    ],
    "pairs": [
        ('{"user": "Name a colour.", "assistant": "Green."}', False, "The first copy stays."),
        ('{"user": "Name a colour.", "assistant": "Green.", "id": 9}', True,
         "Same question and same answer. Other fields are not compared."),
        ('{"user": "Name a colour.", "assistant": "Blue."}', False, "Same question, another answer."),
        ('{"user": "Pick a colour.", "assistant": "Green."}', False, "Same answer, another question."),
    ],
    "messages": [
        ('{"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]}', False,
         "The first copy stays."),
        ('{"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}], "id": 2}',
         True, "Every message the same. Other fields are not compared."),
        ('{"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}, '
         '{"role": "user", "content": "Bye"}, {"role": "assistant", "content": "Bye"}]}', False,
         "Starts the same, but has more messages."),
    ],
}


def _words_help() -> str:
    rows = "\n".join(f"- `{j}` → {len(json.loads(j).split())}: {n}" for j, n in WORD_EXAMPLES)
    return ("Min length and Max length count words. A word is a run of characters between whitespace: space, "
            "tab, line break and the other Unicode spaces, as Python's str.split() cuts text. Punctuation, digits, "
            "symbols and emoji belong to the word they stand in.\n\n## Examples\nValues as written in a .jsonl "
            f"file, and how many words they give:\n\n{rows}\n\n## What is counted\n- A text: the value of "
            "the ticked field, after the JSON is read.\n- A question and its answer: the words of both.\n- A list "
            "of messages: the words of the messages' contents. Roles and field names do not count.\n\nWords are "
            "only a measure of length. The tokenizer, a later step, cuts text in its own way.")


def _duplicates_help() -> str:
    def block(kind: str) -> str:
        lines = DUPLICATE_EXAMPLES[kind]
        return "\n".join(f"- {'removed' if dup else 'kept'}: `{line}` {why}" for line, dup, why in lines)

    return ("Removes every record that is identical, character for character, to an earlier record. The first "
            "copy stays.\n\n## A text\nThe value of the ticked field is compared, after the JSON is read and "
            "with whitespace at its start and end removed. Values of all ticked fields in all files are compared "
            "with each other. Other fields of the line, such as an id, are not.\n\n" + block("texts") +
            "\n\n## A question and its answer\nBoth must be identical.\n\n" + block("pairs") +
            "\n\n## A list of messages\nThe whole list must be identical: every message, its role and content."
            "\n\n" + block("messages") + "\n\n## Earlier\nIn an earlier file (in the order of your files), "
            "an earlier line, or an earlier field of the same line. With a split that comes with your data, only "
            "the training part is searched.")


SHAPE_HELP = """The line below shows your data with what training uses marked: green is learned (the model is
trained to write it), blue is read (the model sees it before what it learns, but is not trained to write it).
Grey is not used.

## A text
Every filled value of a ticked field is one record of its own. The model learns the whole text. Values of one
line are not linked: 100,000 lines with two ticked fields give 200,000 separate records.

```
{"text": "Once upon a time there was a robot."}
```

## A question and its answer
Each line is one record. The model reads the question and learns to write the answer, and to stop where it
ends. Lines with an empty question or answer are skipped.

```
{"user": "What is a robot?", "assistant": "A machine."}
```

A conversation with several turns is one record too, as a list of messages in a field named messages. The model
learns every answer in it, each with the turns before it.

```
{"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]}
```

As the model gets it, a question and its answer is one sequence. The markers are tokens of their own:

```
<|user|> What is a robot? <|end|> <|assistant|> A machine. <|end|>
```

## Which to choose
- To teach a model what text looks like: a text.
- To teach a model to answer requests: a question and its answer. This usually comes second, as fine-tuning of
  a model trained on texts."""


SPLIT_HELP = """## Automatic
The split that comes with your data if there is one, else a random split.

## Provided with the data
Files with _train, _valid or _test in their name. A large part can be cut into several files:

```
stories_train_part001.jsonl
stories_train_part002.jsonl
stories_valid.jsonl
stories_test.jsonl
```

Tick all of them. Or give every line a field split with the value train, valid or test:

```
{"text": "The sea was calm.", "split": "test"}
```

A line with another value, or none, goes into training. The shares are not used. Only the training part is
cleaned.

## Random
The records left after cleaning are shuffled with the random seed. The validation and test shares are taken
out; the rest is for training. Identical texts of at least 6 words always go into the same part."""


class DataConfig(StepConfig):
    source: Literal["catalog", "upload"] = param(
        "upload",
        label="Data source",
        help="Your own files, or a ready-made example dataset if you just want to try Heimgeist out.",
        group="Source",
        widget="alternative",
    )
    dataset: str = param(
        "tiny-shakespeare",
        label="Example dataset",
        help="Downloaded once and kept in Heimgeist's cache.",
        group="Source",
        visible_if=CATALOG,
        widget="cards",
    )
    files: list[str] = param(
        [],
        label="Your files",
        help="Upload one or more .jsonl files and tick the ones to use. Ticked files are combined: their lines "
        "are read one file after the other, in the order shown.\n\nYour files are copied into the project, so it "
        "keeps working if the originals move or change.",
        group="Source",
        visible_if=UPLOAD,
        widget="files",
    )

    shape: Literal["texts", "conversations"] = param(
        "texts",
        label="Each line is",
        help=SHAPE_HELP,
        group="Columns",
    )
    learn_from: list[str] = param(
        [],
        label="Learn from",
        help="The fields whose text the model learns, in all your files. Until you change it, Heimgeist ticks "
        "user, assistant and fields named like text.",
        group="Columns",
        visible_if=TEXTS,
        widget="checklist",
    )
    question_column: str = param(
        "",
        label="Question",
        help="The field with what is asked. The model reads it but does not learn to write it.",
        group="Columns",
        visible_if=CONVERSATIONS,
    )
    answer_column: str = param(
        "",
        label="Answer",
        help="The field with the answer. The model learns to write it, and to stop at its end.",
        group="Columns",
        visible_if=CONVERSATIONS,
    )

    min_words: int = param(
        1,
        label="Min length",
        help="Drop records with fewer words than this. Very short records, such as a lone heading, teach the "
        "model little.\n\n" + _words_help(),
        group="Cleaning",
        unit="words",
        ge=1,
        le=1000,
    )
    max_words: int | None = param(
        None,
        label="Max length",
        help="Drop records with more words than this; empty means no limit. Very long records are often "
        "several texts glued together.\n\n" + _words_help(),
        group="Cleaning",
        unit="words",
        ge=5,
    )
    deduplicate: bool = param(
        True,
        label="Remove duplicates",
        help=_duplicates_help(),
        group="Cleaning",
    )
    remove_eval_overlap: bool = param(
        True,
        label="No overlap with validation/test",
        help="Never test on a text the model was trained on, or the score partly measures what it memorised.\n\n"
        "A training record counts as also being in validation or test if its text is identical, as for Remove "
        "duplicates, and has at least 6 words. Parts in common do not count.\n\nWith a random split, all "
        "copies of such a text go into the same part, so nothing is lost. With a split that comes with your data, "
        "the copies are removed from training.",
        group="Cleaning",
    )

    split_mode: Literal["auto", "provided", "random"] = param(
        "auto",
        label="How to split",
        help=SPLIT_HELP,
        group="Splits",
    )
    valid_fraction: float = param(
        0.05,
        label="Validation share",
        help="With a random split: this share of the records left after cleaning is held out to watch for "
        "overfitting while training. 0.05 means 5 of every 100 records. Not used with a split that comes with "
        "your data.",
        group="Splits",
        ge=0.0,
        le=0.5,
    )
    test_fraction: float = param(
        0.05,
        label="Test share",
        help="With a random split: this share of the records left after cleaning is held out for the final "
        "evaluation. Never tune settings on test scores. Not used with a split that comes with your data.",
        group="Splits",
        ge=0.0,
        le=0.5,
    )
    max_examples: int | None = param(
        None,
        label="Limit training records",
        help="Use a random sample of this many training records (empty = all). Small samples train in minutes, "
        "which is good for experimenting; use everything for the final model.",
        group="Size",
        ge=100,
    )
    seed: int = param(
        0,
        label="Random seed",
        help="Fixes the random choices (the shuffle of a random split, the sample of Limit training records), so "
        "the same settings give the same data.",
        group="Size",
        advanced=True,
        ge=0,
    )


# ==== loading =======================================================================================


@dataclass
class Loaded:
    data: Dataset | None = None
    entry: cat.CatalogEntry | None = None
    columns: dict[str, str] | None = None  # name -> kind (known even before download)
    rows: int | None = None
    origin: str = ""
    error: str | None = None
    reading: Reading | None = None  # files still being read in the background


_DATASETS: dict[tuple, Dataset] = {}  # combined datasets by their files, with what was computed from them
_DATASETS_MAX = 3


def _remember(key: tuple, make: Any) -> Dataset:
    if key not in _DATASETS:
        data = make()
        while len(_DATASETS) >= _DATASETS_MAX:
            _DATASETS.pop(next(iter(_DATASETS)))
        _DATASETS[key] = data
    return _DATASETS[key]


def _file_sig(paths: list[Path]) -> tuple:
    return tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in paths)


def load(cfg: DataConfig, ctx: StepContext, download: bool = False, progress=None) -> Loaded:
    """The ticked data. Uploads are read through their index (see core/data/index.py): a request returns at once
    with ``reading`` set while a file is still being read; with ``progress`` it waits until all are read."""
    if cfg.source == "catalog":
        entry = cat.CATALOG_BY_ID.get(cfg.dataset)
        if entry is None:
            return Loaded(error="Choose an example dataset.")
        out = Loaded(entry=entry, columns=dict(entry.columns), rows=entry.rows, origin=entry.title)
        if download:
            path = cat.download(entry, ctx.cache_dir, progress) if progress else cat.download(entry, ctx.cache_dir)
        elif cat.is_cached(entry, ctx.cache_dir):
            path = cat.cached_path(entry, ctx.cache_dir)
        else:
            return out
        out.data = _remember(("catalog", entry.id, *_file_sig([path])), lambda: from_table(cat.read_entry(entry, path)))
        return out

    if not cfg.files:
        return Loaded(error="Upload a .jsonl file and tick it to use it.")
    assert ctx.uploads_dir is not None
    paths = [ctx.uploads_dir / f for f in cfg.files]
    missing = [p.name for p in paths if not p.is_file()]
    if missing:
        return Loaded(error=f"File(s) not found in the project: {', '.join(missing)}. Upload them again.")
    origin = ", ".join(cfg.files)
    unknown = [p.name for p in paths if detect_format(p) is None]
    if unknown:
        return Loaded(
            error=f"Heimgeist cannot read {', '.join(unknown)}: only JSON Lines files ({', '.join(EXTENSIONS)}) "
            "are supported. The format is taken from the file ending.",
            origin=origin,
        )
    try:
        files, reading = BUILDS.get(paths, progress=progress)
    except (FormatError, OSError) as exc:
        return Loaded(error=str(exc), origin=origin)
    if files is None:
        return Loaded(origin=origin, reading=reading)
    data = _remember(("files", *_file_sig(paths)), lambda: combine(files))
    if data.n_rows == 0:
        return Loaded(error="No records found in the selected file(s).", origin=origin)
    return Loaded(data=data, columns=dict(data.kinds), rows=data.n_rows, origin=origin)


# ==== columns =======================================================================================


def _text_columns(columns: dict[str, str]) -> list[str]:
    return [c for c, k in columns.items() if k == "text" and c != "split"]


def _data_columns(columns: dict[str, str]) -> list[str]:
    return [c for c in columns if c != "split"]


def default_columns(loaded: Loaded) -> list[str]:
    """What is ticked until the user chooses: columns named like text, else the first text column."""
    cols = loaded.columns or {}
    if loaded.entry:
        return [loaded.entry.text_column]
    named = [c for c in _data_columns(cols) if c.strip().lower() in TEXT_COLUMN_NAMES]
    return named or _text_columns(cols)[:1]


@dataclass
class Selection:
    columns: list[str]  # ticked columns, in the data's order; for pairs, the answer column
    problems: list[Finding]
    pair: tuple[str, str] | None = None  # (question, answer) columns: each row is one record
    messages: str | None = None  # a column of conversations with several turns: each value is one record

    @property
    def label(self) -> str | None:
        if self.pair:
            return f"{self.pair[0]} → {self.pair[1]}"
        if self.messages:
            return f"{self.messages} (conversations)"
        return " + ".join(self.columns) or None


def _named(columns: list[str], names: list[str]) -> str | None:
    """The first column named like one of ``names`` (in the order of the names)."""
    lower = {c.strip().lower(): c for c in columns}
    return next((lower[n] for n in names if n in lower), None)


def auto_pair(columns: dict[str, str]) -> tuple[str | None, str | None]:
    """The question and answer columns found by their names."""
    cols = _data_columns(columns)
    return _named(cols, QUESTION_NAMES), _named(cols, ANSWER_NAMES)


def messages_column(loaded: Loaded) -> str | None:
    """A column of conversations with several turns: named like one (messages, conversations, …) or holding
    lists of messages."""
    cols = loaded.columns or {}
    named = _named(_data_columns(cols), MESSAGES_NAMES)
    if named:
        return named
    data = loaded.data
    if data is None:
        return None
    return next((c for c, ex in zip(data.columns, data.examples, strict=False) if ex and _is_messages(ex)), None)


def _resolve_pair(cfg: DataConfig, cols: dict[str, str], loaded: Loaded | None = None) -> Selection:
    found_q, found_a = auto_pair(cols)
    if not (cfg.question_column or cfg.answer_column) and not (found_q and found_a) and loaded is not None:
        m = messages_column(loaded)
        if m:  # conversations with several turns: no question and answer columns to choose
            return Selection(columns=[m], problems=[], messages=m)
    q, a = cfg.question_column or found_q, cfg.answer_column or found_a
    problems: list[Finding] = []
    for field, chosen, what in (("question_column", q, "question"), ("answer_column", a, "answer")):
        if not chosen:
            problems.append(Finding(level="error", params=[field], message=f"Choose the field with the {what}."))
        elif chosen not in cols:
            problems.append(Finding(level="error", params=[field], fix={field: ""},
                                    message=f"The {what} field “{chosen}” is no longer in your data."))
    if q and q == a:
        problems.append(Finding(level="error", params=["question_column", "answer_column"],
                                message="Question and answer must be different fields."))
    if problems:
        return Selection(columns=[], problems=problems)
    assert q and a
    return Selection(columns=[a], problems=[], pair=(q, a))


def resolve_columns(cfg: DataConfig, loaded: Loaded) -> Selection:
    cols = loaded.columns or {}
    if cfg.shape == "conversations":
        return _resolve_pair(cfg, cols, loaded)
    problems: list[Finding] = []
    if cfg.learn_from:
        chosen = [c for c in _data_columns(cols) if c in cfg.learn_from]
        gone = [c for c in cfg.learn_from if c not in cols]
        if gone:
            problems.append(
                Finding(
                    level="error" if not chosen else "warning",
                    params=["learn_from"],
                    fix={"learn_from": []},
                    message=f"Ticked field(s) no longer in your data: {', '.join(gone)}.",
                )
            )
    else:
        chosen = default_columns(loaded)
        if not chosen:
            found = ", ".join(f"{c} ({k})" for c, k in cols.items()) or "none"
            problems.append(
                Finding(level="error", params=["learn_from"], message=f"No field with text found. Found: {found}.")
            )
    return Selection(columns=chosen, problems=problems)


def view(data: Dataset, sel: Selection) -> Dataset:
    """The records as the selection sees them: the data itself, one record per question-and-answer row, or one
    per conversation."""
    if sel.messages is not None:
        key = ("messages", sel.messages)
        if key not in data.cache:
            data.cache[key] = conversations(data, sel.messages)
        return data.cache[key]
    if sel.pair is None:
        return data
    key = ("pairs", *sel.pair)
    if key not in data.cache:
        data.cache[key] = pairs(data, *sel.pair)
    return data.cache[key]


def selected(data: Dataset, sel: Selection) -> np.ndarray:
    """The records of the ticked columns, in data order: row after row, each row's columns in data order."""
    key = ("selected", tuple(sel.columns))
    if key not in data.cache:
        ids = [data.columns.index(c) for c in sel.columns if c in data.columns]
        cells = np.flatnonzero(np.isin(data.cell_col, ids))
        data.cache[key] = cells[np.lexsort((data.cell_col[cells], data.cell_row[cells]))]
    return data.cache[key]


def _unused_rows(data: Dataset, sel: Selection) -> int:
    """Rows with nothing in any ticked column (for pairs: without a question or an answer)."""
    data = view(data, sel)
    key = ("unused", tuple(sel.columns))
    if key not in data.cache:
        used = np.zeros(data.n_rows, dtype=bool)
        used[data.cell_row[selected(data, sel)]] = True
        data.cache[key] = data.n_rows - int(used.sum())
    return data.cache[key]


def _fixed(data: Dataset, key: tuple, make: Any) -> Any:
    """What does not depend on the cleaning settings, computed once per choice of columns and split."""
    if key not in data.cache:
        data.cache[key] = make()
    return data.cache[key]


def word_stats(texts: list[str]) -> dict:
    words: Counter[str] = Counter()
    for t in texts:
        words.update(t.split())
    total = sum(words.values())
    return {
        "words": total,
        "different": len(words),
        "mean_length": total / len(texts) if texts else 0.0,
        "characters": sum(map(len, texts)),
        "top": words.most_common(TOP_WORDS),
    }


def _column_options(loaded: Loaded, chosen: list[str]) -> list[Option]:
    """One entry per column, with how many records fill it."""
    out = []
    d = loaded.data
    filled = d.filled if d is not None else None
    for c in _data_columns(loaded.columns or {}):
        hint = None
        if d is not None and filled is not None:
            i = d.columns.index(c) if c in d.columns else None
            n = int(filled[i]) if i is not None else 0
            hint = f"{n:,} record{'' if n == 1 else 's'}"
        out.append(Option(value=c, label=c, hint=hint, default=c in chosen))
    return out


def _split_mode(cfg: DataConfig, has_split: bool) -> str:
    if cfg.split_mode != "auto":
        return cfg.split_mode
    return "provided" if has_split else "random"


# ==== format guide ==================================================================================

# Shown on the page: one line of each kind of record, and how to name files for a split of your own.
FORMAT_EXAMPLES = [
    {"label": "A text", "code": '{"text": "Once upon a time there was a robot."}'},
    {"label": "A question and its answer", "code": '{"user": "What is a robot?", "assistant": "A machine."}'},
]
SPLIT_FILES = ["name_train.jsonl", "name_valid.jsonl", "name_test.jsonl"]

# The full explanation. The GUI understands "## " headings, "- " lists and ``` code blocks.
FORMAT_HELP = r"""Heimgeist reads JSON Lines (.jsonl): one JSON object per line, UTF-8.

## A text
Plain text goes in a field named text. Use it for stories, articles, notes or code.

```
{"text": "Once upon a time there was a robot."}
{"text": "def add(a, b):\n    return a + b"}
```

## Questions and answers
One question and its answer per line, in two fields.

```
{"user": "What is a robot?", "assistant": "A machine that acts on its own."}
{"user": "Name a colour.", "assistant": "Green."}
```

The pair is found by its field names. For the question: user, question, prompt, instruction, input or query.
For the answer: assistant, answer, response, completion, output or solution. Any other two fields can be
picked by hand under What to learn from.

```
{"instruction": "Add 2 and 3.", "output": "5"}
{"prompt": "Name a colour.", "completion": "Green."}
```

## Conversations with several turns
A list of messages in a field named messages (or conversations), each with a role (user or assistant) and its
content. Choose “A question and its answer” under What to learn from: the model learns every answer, each with
the turns before it.

```
{"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]}
```

The roles human and gpt, and the fields from and value, are read too. A system message is put in front of the
first question.

## Writing a value
Inside a value, write a line break as \n, a tab as \t, a quote as \" and a backslash as \\.

```
{"text": "It said: \"Hello!\"\nThen it left."}
```

Other fields are ignored, and empty lines are skipped.

```
{"id": 7, "author": "me", "text": "The end."}
```

## Your own validation and test set
Heimgeist holds records back by itself. To choose them yourself, upload one file per part, with _train,
_valid or _test in its name, and tick all of them:

```
stories_train.jsonl
stories_valid.jsonl
stories_test.jsonl
```

## Large files
A file of several gigabytes is easier to copy and upload in parts. Cut it at line breaks, never inside a line,
and number the parts. Each part keeps _train, _valid or _test in its name. Tick all parts: together they are
one dataset.

```
stories_train_part001.jsonl
stories_train_part002.jsonl
stories_train_part003.jsonl
```

## Not supported
Markers typed into a text are ordinary characters, not markers, and the whole text is learned, the questions
included:

```
{"text": "<|user|>Hi<|end|><|assistant|>Hello<|end|>"}
```

Write each as a question and its answer, or as a list of messages, instead. Heimgeist adds the markers itself.

## If a file is not accepted
- It must be saved as UTF-8.
- The name must end in .jsonl.
- A JSON list ([ ... ]) is not JSON Lines: remove the brackets and the commas between the objects.
- Each object must be on one line: a line break inside a value is written \n.
- Empty values are skipped."""


MARKERS = ("<|user|>", "<|assistant|>", "<|end|>")
HINT_SAMPLE = 20  # values per column looked at for the format hints


def _format_hints(data: Dataset) -> list[Finding]:
    """Warnings for data in a shape Heimgeist would learn differently than meant: several turns in a list of
    messages, and conversation markers typed into text. Looks at the first values of each column."""
    if "format_hints" not in data.cache:
        out: list[Finding] = []
        for ci, name in enumerate(data.columns):
            cells = np.flatnonzero(data.cell_col == ci)[:HINT_SAMPLE]
            texts = data.texts(cells) if len(cells) else []
            if any(_is_messages(t) for t in texts):
                out.append(Finding(level="warning", params=["shape"], fix={"shape": "conversations"},
                                   message=f"The field {name} holds conversations with several turns (lists of "
                                   "messages). As texts they would be learned as JSON. Learn them as "
                                   "conversations instead?"))
            elif any(m in t for t in texts for m in MARKERS):
                out.append(Finding(level="warning", params=["files"], message=f"The field {name} contains markers "
                                   "such as <|user|> typed into the text. Typed markers are ordinary characters, "
                                   "and the whole text is learned, the questions included. Put the question and "
                                   "the answer into two fields instead, e.g. {\"user\": \"…\", \"assistant\": "
                                   "\"…\"}: Heimgeist adds the markers itself."))
        data.cache["format_hints"] = out
    return list(data.cache["format_hints"])


def _is_messages(text: str) -> bool:
    if not text.lstrip().startswith("["):
        return False
    try:
        v = json.loads(text)
    except ValueError:
        return False
    return isinstance(v, list) and any(isinstance(m, dict) and ("role" in m or "from" in m) for m in v)


def _size(n: int) -> str:
    return f"{n / 1e6:.1f} MB" if n >= 1e6 else f"{max(1, round(n / 1e3))} kB"


# ==== explanations with the user's data ===========================================================

PREVIEW_SCAN = 2_000  # the line shown is the one with the most ticked fields among this many records


def _preview_row(data: Dataset, sel: Selection) -> int | None:
    """The line to show: the first with the most ticked fields filled; for conversations, the first that gives
    a record."""
    v = view(data, sel)
    cells = selected(v, sel)[:PREVIEW_SCAN]
    if not len(cells):
        return None
    if sel.messages:
        first = cells[:20]
        return int(next((v.cell_row[c] for c, t in zip(first, v.texts(first), strict=True) if t), v.cell_row[cells[0]]))
    rows, counts = np.unique(v.cell_row[cells], return_counts=True)
    return int(rows[np.argmax(counts)])


def _record_preview(cfg: DataConfig, loaded: Loaded, sel: Selection) -> Panel | None:
    data = loaded.data
    if data is None or not sel.columns:
        return None
    row = _preview_row(data, sel)
    if row is None:
        return None
    raw = data.line(row)
    with_split = _split_mode(cfg, data.row_split is not None) == "provided" and data.split_source == "field"
    try:
        if sel.messages:
            shown = messages_preview(raw.text, sel.messages, with_split)
        elif sel.pair:
            shown = pair_preview(raw.text, *sel.pair, data.kinds, with_split)
        else:
            shown = texts_preview(raw.text, sel.columns, data.kinds, with_split)
    except ValueError:  # not readable as one object after all; the line is skipped when preparing
        return None
    where = (f"{raw.file}, line {raw.number:,}" if raw.number else raw.file) if raw.file else None
    if where is None and loaded.entry:
        where = f"{loaded.entry.title}, as a .jsonl line"
    return Panel(type="record_preview", title="", substep="columns",
                 data={"where": where, "segments": shown})


def _usable(cfg: DataConfig, loaded: Loaded) -> bool:
    has_split = SPLIT_FIELD in (loaded.columns or {})
    return bool(loaded.data) and (has_split or cfg.split_mode != "provided")


def _split_parts(data: Dataset) -> dict[str, int]:
    """Lines per part of a split that comes with the data."""
    assert data.row_split is not None
    n = np.bincount(data.row_split, minlength=SPLIT_UNKNOWN + 1)
    out = {k: int(n[c]) for k, c in SPLIT_CODES.items()}
    out["train"] += int(n[SPLIT_UNKNOWN])
    return out


def _split_options(cfg: DataConfig, loaded: Loaded) -> list[Option]:
    data = loaded.data
    has_split = data is not None and data.row_split is not None
    found = None
    if data is not None and has_split:
        found = " · ".join(f"{k} {n:,}" for k, n in _split_parts(data).items())
    elif data is not None:
        found = "none in your data"
    return [
        Option(value="auto", label="Automatic",
               hint=(f"{'provided' if has_split else 'random'}" if data is not None else None)),
        Option(value="provided", label="Provided with the data", hint=found),
        Option(value="random", label="Random"),
    ]


# ==== the step ======================================================================================


class DataStep(Step):
    id = "data"
    title = "Dataset"
    milestone = "M1"
    summary = "A model only learns what is in its data. Add your text, clean it and hold some of it back for testing."
    Config = DataConfig
    runnable = True
    run_label = "Prepare dataset"
    rerun_label = "Update dataset"
    summary_page = True

    def substeps(self, task: str) -> list[Substep]:
        return [
            Substep(
                id="source",
                title="Your data",
                summary="Add the text your model should learn from.",
                help="Your model will write like the text you give it here, and it knows nothing else. Pick "
                "text that looks like what you want it to produce.\n\nHow much? A few hundred kilobytes are "
                "enough to see it pick up words and style. More text gives noticeably better results, and "
                "takes longer to train.",
                groups=["Source"],
            ),
            Substep(
                id="columns",
                title="What to learn from",
                summary="Which fields of each line the model learns from.",
                help="Heimgeist usually finds the right fields by themselves (text, user, assistant and similar). "
                "One line of your data is shown with the text that training uses marked, so you can check the "
                "choice before anything is prepared.",
                groups=["Columns"],
            ),
            Substep(
                id="cleaning",
                title="Cleaning",
                summary="Remove records that teach little or the wrong things.",
                help="The defaults are safe for most data. Change them if you see junk in your records.\n\n"
                "The filters run in this order, each on what the one before kept: empty, too short, too long, "
                "duplicates, also in validation/test. After preparing, the results show what each removed, with "
                "examples, so you can check that nothing useful was lost.",
                groups=["Cleaning"],
            ),
            Substep(
                id="splits",
                title="Splits & size",
                summary="Hold some records back to test the model on text it has never seen.",
                help="A model can memorise its training text. To see whether it learned something general, "
                "Heimgeist keeps records aside:\n\nValidation is checked while training, so you see when more "
                "training stops helping.\n\nTest is used once, at the end, for an honest score.\n\n5% each is "
                "a good default.",
                groups=["Splits", "Size"],
            ),
            Substep(
                id="prepare",
                title="Prepare",
                summary="Apply your choices to the whole dataset.",
                final=True,
            ),
        ]

    def substep_blocked(self, substep_id: str, cfg: DataConfig, ctx: StepContext) -> str | None:
        if substep_id != "source":
            return None
        if cfg.source == "upload" and not cfg.files:
            return "Upload a .jsonl file and tick it."
        loaded = load(cfg, ctx)
        if loaded.error:
            return loaded.error
        if loaded.reading:
            return "Wait until the files are read."
        if not loaded.rows:
            return "No records could be read from the data."
        return None

    def run_signature(self, cfg: DataConfig, ctx: StepContext) -> Any:
        """Only the settings of the chosen kind of record: data prepared as texts before questions and answers
        existed stays up to date."""
        d = cfg.model_dump(mode="json")
        drop = ("shape", "question_column", "answer_column") if cfg.shape == "texts" else ("learn_from",)
        return {k: v for k, v in d.items() if k not in drop}

    def reading(self, cfg: DataConfig, ctx: StepContext) -> Reading | None:
        return load(cfg, ctx).reading if cfg.source == "upload" and cfg.files else None

    # ---- guidance -----------------------------------------------------------------------------------

    def options(self, cfg: DataConfig, ctx: StepContext) -> dict[str, list[Option]]:
        out: dict[str, list[Option]] = {
            "source": [
                Option(value="upload", label="Use your own files"),
                Option(value="catalog", label="No data at hand? Try an example dataset"),
            ],
            "dataset": [
                Option(
                    value=e.id,
                    label=e.title,
                    hint=f"{e.size_bytes / 1e6:.1f} MB · {e.rows:,} records · {e.license}",
                    description=e.description,
                )
                for e in cat.CATALOG
            ],
            "files": [
                Option(value=p.name, label=p.name, hint=_size(p.stat().st_size) + (
                    f" · {part}" if (part := split_from_filename(p)) else ""))
                for p in sorted(ctx.uploads_dir.iterdir())
                if p.is_file()
            ]
            if ctx.uploads_dir
            else [],
        }
        out["shape"] = [Option(value="texts", label="A text"),
                        Option(value="conversations", label="A question and its answer")]
        loaded = load(cfg, ctx)
        out["split_mode"] = _split_options(cfg, loaded)
        if loaded.columns:
            out["learn_from"] = _column_options(loaded, resolve_columns(cfg, loaded).columns)
            found_q, found_a = auto_pair(loaded.columns)
            choices = [o for o in _column_options(loaded, []) if loaded.columns.get(str(o.value)) == "text"]
            messages = resolve_columns(cfg, loaded).messages if cfg.shape == "conversations" else None
            for field, found in (("question_column", found_q), ("answer_column", found_a)):
                if messages:  # whole conversations in one field: nothing to choose, every turn is used
                    auto = Option(value="", label=f"Automatic (from {messages}, every turn)")
                else:
                    auto = Option(value="", label=f"Automatic ({found})" if found else "Choose…")
                out[field] = [auto, *(Option(value=o.value, label=o.label, hint=o.hint) for o in choices)]
        return out

    def check(self, cfg: DataConfig, ctx: StepContext) -> list[Finding]:
        out: list[Finding] = []
        if cfg.source == "upload" and not cfg.files:
            return [Finding(level="info", message="Add a .jsonl file to get started.", params=["files"])]
        loaded = load(cfg, ctx)
        if loaded.error:
            out.append(
                Finding(level="error", message=loaded.error, params=["dataset" if cfg.source == "catalog" else "files"])
            )
            return out
        if loaded.reading:
            return out
        sel = resolve_columns(cfg, loaded)
        if loaded.data:
            for w in dict.fromkeys(loaded.data.warnings):
                if sel.messages and w == nested_warning([sel.messages]):
                    continue  # read as conversations, not kept as JSON text
                out.append(Finding(level="warning", message=w, params=["files"]))
        out += sel.problems
        both = messages_column(loaded) if sel.pair else None
        if both:
            out.append(Finding(level="warning", params=["files"],
                               message=f"Your files hold questions with answers ({sel.pair[0]} → {sel.pair[1]}) and "
                               f"conversations with several turns ({both}). Only the questions with answers are "
                               "used. Write every record as a list of messages to use both: a question with its "
                               "answer is a conversation of one turn."))
        if sel.messages:
            out.append(Finding(level="info", params=["question_column", "answer_column"],
                               message=f"The field {sel.messages} holds conversations with several turns: each is "
                               "one record, and the model learns every answer in it."))
        if sel.columns and loaded.data:
            unused = _unused_rows(loaded.data, sel)
            if unused:
                out.append(
                    Finding(
                        level="info",
                        params=["answer_column"] if sel.pair else ["learn_from"],
                        message=f"{unused:,} of {loaded.data.n_rows:,} lines "
                        + ("lack a question or an answer" if sel.pair else "have nothing in the ticked fields")
                        + " and are not used.",
                    )
                )
        if loaded.data:
            out += [f for f in _format_hints(loaded.data) if not (sel.messages and f.params == ["shape"])]
        found_q, found_a = auto_pair(loaded.columns or {})
        if cfg.shape == "texts" and found_q and found_a and {found_q, found_a} <= set(sel.columns):
            out.append(
                Finding(
                    level="tip",
                    params=["shape"],
                    fix={"shape": "conversations"},
                    message=f"Your data has the fields {found_q} and {found_a}. As texts, the model learns them "
                    "apart and never learns to answer. Learn each line as a question with its answer instead?",
                )
            )

        has_split = SPLIT_FIELD in (loaded.columns or {})
        mode = _split_mode(cfg, has_split)
        named = [f for f in cfg.files if split_from_filename(Path(f))] if cfg.source == "upload" else []
        if named and len(named) < len(cfg.files) and not (loaded.data and loaded.data.split_source == "field"):
            plain = [f for f in cfg.files if f not in named]
            out.append(Finding(level="warning", params=["files"],
                               message=f"Only some file names contain _train, _valid or _test (not "
                               f"{', '.join(plain)}), so the file names are not used for the split."))
        if cfg.split_mode == "provided" and not has_split:
            out.append(
                Finding(
                    level="error",
                    params=["split_mode"],
                    fix={"split_mode": "auto"},
                    message="The data has no split of its own: no line has a split field, and the ticked files are "
                    "not all named like name_train.jsonl, name_valid.jsonl, name_test.jsonl.",
                )
            )
        if mode != "provided" and cfg.valid_fraction + cfg.test_fraction >= 0.9:
            out.append(
                Finding(
                    level="error",
                    params=["valid_fraction", "test_fraction"],
                    message="Validation and test together would leave almost nothing for training.",
                )
            )
        if mode != "provided" and cfg.valid_fraction == 0:
            out.append(
                Finding(
                    level="warning",
                    params=["valid_fraction"],
                    fix={"valid_fraction": 0.05},
                    message="Without a validation set you cannot see when the model starts to overfit.",
                )
            )
        if cfg.max_words is not None and cfg.max_words < 20:
            out.append(
                Finding(
                    level="warning",
                    params=["max_words"],
                    message=f"A limit of {cfg.max_words} words removes many records, and the model never sees "
                    "longer texts.",
                )
            )
        if cfg.max_examples is not None and cfg.max_examples < 5_000:
            out.append(
                Finding(
                    level="info",
                    params=["max_examples"],
                    message="With fewer than 5k records the model will mostly memorise. Fine for checking that "
                    "everything runs.",
                )
            )
        if not cfg.remove_eval_overlap:
            out.append(
                Finding(
                    level="tip",
                    params=["remove_eval_overlap"],
                    fix={"remove_eval_overlap": True},
                    message="Without the overlap filter, test texts may also be in the training data, so test "
                    "scores can look better than the model is.",
                )
            )
        return out

    def derive(self, cfg: DataConfig, ctx: StepContext) -> list[Metric]:
        loaded = load(cfg, ctx)
        if loaded.error or not loaded.columns:
            return []
        out: list[Metric] = []
        sel = resolve_columns(cfg, loaded)
        counts = training_counts(cfg, loaded.data, sel) if loaded.data and sel.columns and _usable(cfg, loaded) \
            else None
        if counts:
            # The numbers add up: all records = for training + held back + removed.
            out = [
                Metric(key="train", label="Records for training", value=counts["train"]),
                Metric(key="total", label="Records in your data", value=counts["total"],
                       help="Every filled value of a ticked field is one record."),
                Metric(key="held", label="Held back for validation and test", value=counts["held"]),
                Metric(key="removed", label="Removed by cleaning", value=counts["removed"]),
            ]
        elif loaded.entry:
            out = [Metric(key="total", label="Records in your data", value=loaded.rows or 0)]
        if loaded.entry and not cat.is_cached(loaded.entry, ctx.cache_dir):
            size = f"{loaded.entry.size_bytes / 1e6:.1f} MB on first run"
            out.append(Metric(key="download", label="Download", value=size))
        return out

    def guide(self, cfg: DataConfig, ctx: StepContext) -> list[Panel]:
        panels: list[Panel] = []
        if cfg.source == "upload":
            examples = FORMAT_EXAMPLES[::-1] if ctx.project.kind == "finetune" else FORMAT_EXAMPLES  # answers first
            panels.append(
                Panel(
                    type="format_guide",
                    title="What a file looks like",
                    help=FORMAT_HELP,
                    substep="source",
                    data={"examples": examples, "split_files": SPLIT_FILES},
                )
            )
        if cfg.source == "upload" and not cfg.files:
            return panels
        loaded = load(cfg, ctx)
        if loaded.error or loaded.reading or loaded.data is None:
            return panels
        sel = resolve_columns(cfg, loaded)
        preview = _record_preview(cfg, loaded, sel)
        if preview:
            panels.append(preview)
        return panels

    def disabled(self, cfg: DataConfig, ctx: StepContext) -> dict[str, str]:
        loaded = load(cfg, ctx)
        has_split = loaded.data is not None and loaded.data.row_split is not None
        if _split_mode(cfg, has_split) != "provided":
            return {}
        why = "Not used with a provided split."
        return {"valid_fraction": why, "test_fraction": why}

    # ---- work -----------------------------------------------------------------------------------------

    def run(self, cfg: DataConfig, rc: RunContext) -> None:
        ctx = rc.ctx
        p = rc.progress
        loaded = load(cfg, ctx, download=True, progress=scaled(p, 0.0, 0.3))
        if loaded.error or loaded.data is None:
            raise ValueError(loaded.error or "The data could not be loaded.")
        p(0.3, "Cleaning and splitting…")
        sel = resolve_columns(cfg, loaded)
        if not sel.columns:
            raise ValueError(" ".join(f.message for f in sel.problems) or "No field to learn from.")
        stats = _prepare(cfg, rc, loaded.data, sel)
        source = {"origin": loaded.origin}
        if loaded.entry:
            source.update(
                license=loaded.entry.license, homepage=loaded.entry.homepage, description=loaded.entry.description
            )
        stats["source"] = source
        (rc.out_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False))
        (rc.out_dir / "dataset.json").write_text(
            json.dumps(
                {"columns": list(sel.pair or sel.columns), "splits": stats["splits"], "fields": [FIELD],
                 "labels": stats["labels"], "shape": stats["shape"]},
                indent=2,
                ensure_ascii=False,
            )
        )

    # ---- results --------------------------------------------------------------------------------------

    def report(self, cfg: DataConfig, out_dir: Path, ctx: StepContext) -> list[Panel]:
        f = out_dir / "stats.json"
        if not f.is_file():
            return []
        st = json.loads(f.read_text())
        panels = _report(st, cfg)
        src = st["source"]
        if src.get("license"):
            panels.append(
                Panel(
                    type="note",
                    title=f"About {src['origin']}",
                    data={"text": src.get("description", ""), "license": src["license"], "url": src.get("homepage")},
                )
            )
        return panels

    def query(self, name: str, params: dict[str, str], out_dir: Path) -> dict:
        if name != "records":
            raise KeyError(name)
        split = params.get("split", "train")
        if split not in SPLIT_LABELS:
            raise KeyError(split)
        offset = max(0, int(params.get("offset", 0)))
        limit = min(200, max(1, int(params.get("limit", 25))))
        needle = params.get("q", "").strip().lower()
        path = out_dir / f"{split}.jsonl"
        starts = _line_starts(path)
        more = False
        if needle:
            hits, more, records = _search(path, needle, offset + limit)
            page = list(zip(hits[offset:], records[offset:], strict=False))  # records stop at a page
            total = len(hits)
        else:
            page = list(zip(range(offset, min(offset + limit, len(starts))),
                            _read_lines(path, starts[offset : offset + limit]), strict=True))
            total = len(starts)
        if any(MESSAGES in r for _, r in page):
            cols = [{"key": QUESTION, "label": "First question", "numeric": False},
                    {"key": ANSWER, "label": "First answer", "numeric": False},
                    {"key": "turns", "label": "Turns", "numeric": True}]
            page = [(i, {**r, "turns": len(r.get(MESSAGES) or []) // 2 or 1}) for i, r in page]
        elif any(ANSWER in r for _, r in page):
            cols = [{"key": QUESTION, "label": "Question", "numeric": False},
                    {"key": ANSWER, "label": "Answer", "numeric": False}]
        else:
            cols = [{"key": FIELD, "label": "Text", "numeric": False}]
        if any("column" in r for _, r in page) or split_has_columns(path):
            cols.append({"key": "column", "label": "Field", "numeric": False})
        cols.append({"key": "words", "label": "Words", "numeric": True})
        rows = [{"#": i + 1, **r, "words": n_words(r[FIELD])} for i, r in page]
        return {"total": total, "more": more, "columns": cols, "rows": rows}


# ==== preparation ===================================================================================


@dataclass
class Partition:
    """Positions of records in the dataset (see core/data/index.py), each part in data order."""

    mode: str
    raw: np.ndarray  # what the cleaning started with
    total: int  # all records, whatever happened to them
    valid: np.ndarray
    test: np.ndarray
    result: CleaningResult  # its positions count within ``raw``
    train: np.ndarray  # what is trained on
    notes: list[str]


def split_and_clean(cfg: DataConfig, data: Dataset, sel: Selection) -> Partition:
    """A random split is cut from the cleaned records, so each share is a share of what can be used. A split that
    comes with the data is kept as it is, and only its training part is cleaned."""
    records = selected(data, sel)
    words, hashes = data.cell_words, data.cell_hash
    mode = _split_mode(cfg, data.row_split is not None)
    notes: list[str] = []
    opts = TextCleaning(
        min_words=cfg.min_words,
        max_words=cfg.max_words,
        deduplicate=cfg.deduplicate,
        remove_eval_overlap=cfg.remove_eval_overlap and mode == "provided",
        seed=cfg.seed,
    )
    if mode == "provided":
        assert data.row_split is not None
        part = data.row_split[data.cell_row[records]]
        unknown = int((part == SPLIT_UNKNOWN).sum())
        if unknown:
            notes.append(f"{unknown:,} records had an unknown split name and were put into training.")
        raw = records[(part == SPLIT_CODES["train"]) | (part == SPLIT_UNKNOWN)]
        valid, test = records[part == SPLIT_CODES["valid"]], records[part == SPLIT_CODES["test"]]
        held = np.concatenate([valid, test])
        key = ("provided", tuple(sel.columns))
        first = _fixed(data, (*key, "first"), lambda: first_copies(hashes[raw]))
        in_eval = _fixed(data, (*key, "in_eval"), lambda: np.isin(
            hashes[raw], hashes[held[words[held] >= EVAL_OVERLAP_MIN_WORDS]]))
        result = clean(words[raw], hashes[raw], opts, first=first, in_eval=in_eval)
        rest = raw[result.kept]
    else:
        raw = records
        key = ("random", tuple(sel.columns))
        first = _fixed(data, (*key, "first"), lambda: first_copies(hashes[raw]))
        result = clean(words[raw], hashes[raw], opts, first=first)
        kept = raw[result.kept]
        # Identical texts stay together, so none of them is both trained on and tested on.
        group = None
        if cfg.remove_eval_overlap:
            group = _fixed(data, (*key, "groups"), lambda: groups(
                hashes[raw], words[raw] >= EVAL_OVERLAP_MIN_WORDS))[result.kept]
        tr, va, te = random_split(len(kept), cfg.valid_fraction, cfg.test_fraction, cfg.seed, group=group)
        rest, valid, test = kept[tr], kept[va], kept[te]
    train = rest[subsample(len(rest), cfg.max_examples, cfg.seed)]
    if len(train) < len(rest):
        result.stages.append(
            Stage(
                "sample",
                f"Random sample of {cfg.max_examples:,} for training",
                "'Limit training records' keeps a random subset; the rest is not used.",
                removed=len(rest) - len(train),
                remaining=len(train),
            )
        )
    return Partition(mode, raw, len(records), valid, test, result, train, notes)


def training_counts(cfg: DataConfig, data: Dataset, sel: Selection) -> dict[str, int] | None:
    """How many records the data gives and how many would be trained on, with the current settings. Remembered on
    the dataset, so going back to earlier settings costs nothing."""
    data = view(data, sel)
    key = ("counts", tuple(sel.columns), cfg.model_dump_json())
    if key not in data.cache:
        try:
            part = split_and_clean(cfg, data, sel)
        except ValueError:  # e.g. validation and test would use up everything; check() says so
            return None
        held = len(part.valid) + len(part.test)
        train = len(part.train)
        data.cache[key] = {"train": train, "held": held, "removed": part.total - held - train, "total": part.total,
                           "stages": {st.key: st.removed for st in part.result.stages}}
    return data.cache[key]


STATS_SAMPLE = 50_000  # word and character statistics come from at most this many training records


def _prepare(cfg: DataConfig, rc: RunContext, data: Dataset, sel: Selection) -> dict:
    p = rc.progress
    data = view(data, sel)
    part = split_and_clean(cfg, data, sel)
    mode, valid, test, train = part.mode, part.valid, part.test, part.train
    stages, notes, result = part.result.stages, part.notes, part.result
    for st in stages:
        if len(st.example_at):
            st.examples = [[t] for t in data.texts(part.raw[st.example_at])]

    # Every kept record goes to its split file, read in file order: memory stays small, however large the data.
    splits = {"train": train, "valid": valid, "test": test}
    target = np.full(len(data.cell_row), -1, dtype=np.int8)
    for code, ids in enumerate(splits.values()):
        target[ids] = code
    records = selected(data, sel)
    records = records[target[records] >= 0]
    names = list(splits)
    total = max(1, len(records))
    outs = [(rc.out_dir / f"{name}.jsonl").open("w", encoding="utf-8") for name in names]
    try:
        def progress(i: int) -> None:
            p(0.3 + 0.55 * i / total, f"Writing records… {i:,} of {total:,}")

        if sel.messages:  # all turns, and the first apart (where one question and its answer is shown or asked)
            recs = ({FIELD: messages_text(m), QUESTION: m[0]["content"], ANSWER: m[1]["content"], MESSAGES: m}
                    if m else None for m in data.stream_messages(records, progress=progress))
        elif sel.pair:  # the text (for the tokenizer and statistics) and question and answer apart
            recs = ({FIELD: as_text(q, a), QUESTION: q, ANSWER: a}
                    for q, a in data.stream_pairs(records, progress=progress))
        else:
            recs = ({FIELD: text, "column": data.columns[data.cell_col[cell]]}
                    for cell, text in zip(records.tolist(), data.stream(records, progress=progress), strict=True))
        skipped = [0, 0, 0]
        for cell, rec in zip(records.tolist(), recs, strict=True):
            if rec is None:  # not a conversation with an answer
                skipped[target[cell]] += 1
                continue
            outs[target[cell]].write(json.dumps(rec, ensure_ascii=False) + "\n")
    finally:
        for f in outs:
            f.close()
    if sum(skipped):
        notes = [*notes, f"{sum(skipped):,} values were not a conversation with an answer (a list of messages with "
                 "at least one question and its answer) and were skipped."]

    # Written in the order the files were read; shuffled now, so no split runs through one upload after another.
    for i, name in enumerate(names):
        p(0.85 + 0.05 * i / len(names), "Shuffling the records…")
        shuffle_lines(rc.out_dir / f"{name}.jsonl", cfg.seed + i)

    p(0.9, "Statistics…")
    mixture = _mixture(data, selected(data, sel), splits)
    sample = np.sort(train[subsample(len(train), STATS_SAMPLE, cfg.seed)])
    texts = list(data.stream(sample))
    n_words_train = int(data.cell_words[train].sum())
    words = word_stats(texts)
    words.update(words=n_words_train, characters=int(data.cell_chars[train].sum()),
                 mean_length=n_words_train / len(train) if len(train) else 0.0,
                 sample=len(sample) if len(sample) < len(train) else None)
    return {
        "fields": [FIELD],
        "shape": "conversations" if sel.pair or sel.messages else "texts",
        "labels": {FIELD: sel.label},
        "splits": {k: len(v) - skipped[i] for i, (k, v) in enumerate(splits.items())},
        "split_mode": mode,
        "funnel": {
            "start": result.start,
            "stages": [_stage_json(s) for s in stages],
            "columns": [sel.label],
            "notes": notes,
        },
        "mixture": mixture,
        "raw_histograms": {FIELD: auto_histogram(data.cell_words[part.raw])},
        "words": words,
        "languages": {FIELD: language_stats(texts)},
    }


def _mixture(data: Dataset, read: np.ndarray, splits: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    """How each file went into the prepared data: records read from it, records in each split, and the words and
    characters it gives the training set (the mixture the model learns from)."""
    names = [name for name, _ in data.sources] or ["(data)"]
    n = len(names)

    def per_file(cells: np.ndarray, weights: np.ndarray | None = None) -> list[int]:
        idx = data.source_of(data.cell_row[cells])
        w = None if weights is None else weights[cells].astype(np.float64)
        return [int(x) for x in np.bincount(idx, weights=w, minlength=n)[:n]]

    counts = {"read": per_file(read), **{k: per_file(v) for k, v in splits.items()}}
    words, chars = per_file(splits["train"], data.cell_words), per_file(splits["train"], data.cell_chars)
    total_chars = max(1, sum(chars))
    return [{"file": name, **{k: c[i] for k, c in counts.items()}, "train_words": words[i],
             "train_characters": chars[i], "train_share": chars[i] / total_chars} for i, name in enumerate(names)]


def _stage_json(s: Stage) -> dict:
    return {
        "key": s.key,
        "label": s.label,
        "help": s.help,
        "removed": s.removed,
        "remaining": s.remaining,
        "examples": s.examples,
    }


def _report(st: dict, cfg: DataConfig) -> list[Panel]:
    s = st["languages"][FIELD]
    words = st.get("words") or word_stats([])  # absent in results prepared by an earlier version
    sampled = (f"\n\nCounted in a random sample of {words['sample']:,} training records, which gives the same "
               "picture as all of them." if words.get("sample") else "")
    series = [{"key": FIELD, "label": st["labels"][FIELD]}]
    items = [{"label": f"{SPLIT_LABELS[k]} records", "value": v} for k, v in st["splits"].items()]
    if words["words"]:
        items += [
            {"label": "Words", "value": words["words"]},
            {"label": "Different words" + (f" (in {words['sample']:,} records)" if words.get("sample") else ""),
             "value": words["different"]},
            {"label": "Words per record", "value": round(words["mean_length"], 1)},
            {"label": "Characters", "value": words["characters"]},
        ]
    panels = [
        Panel(
            type="metrics",
            title="Your dataset",
            help="A record is one filled value of a ticked field, so one line can give several "
            "records. Validation and test records are held back from training on purpose.\n\nWords and "
            "characters are counted in the training set. A word is a run of characters between whitespace (spaces, "
            "tabs, line breaks), so “robot.” and “robot” count as different words. Code has no words in the "
            "language sense; look at the characters there.",
            data={"note": {"provided": "The split that came with the data.", "random": "A random split."}.get(
                    st["split_mode"]
                ),
                "items": items},
        ),
        Panel(
            type="funnel",
            title="What the cleaning removed",
            help="Each filter runs on what the one before it kept. Click a filter to see examples of what it "
            "removed: if they look useful to you, loosen that setting.\n\nWith a random split, all records are "
            "cleaned first and the validation and test shares are then taken from what is left. A split that "
            "comes with your data is kept, and only its training part is cleaned.",
            data=st["funnel"],
        ),
        Panel(
            type="histograms",
            title="Record length before cleaning",
            help="How many records have a given number of words. The shaded part is removed by "
            "“Max length”. A tall bar at the far left often means headings or fragments, which “Min length” "
            "removes.",
            data={
                "series": [{**x, **st["raw_histograms"][x["key"]]} for x in series],
                "cutoff": cfg.max_words,
                "unit": "words",
                "count_label": "records",
            },
        ),
    ]
    if words["top"]:
        panels.append(
            Panel(
                type="top_words",
                title="Most frequent words",
                help="What your model will see most often. If something unwanted shows up here, such as page "
                "headers or markup, clean your file before training." + sampled,
                data={"series": [{**x, "words": words["top"]} for x in series]},
            )
        )
    panels += [
        Panel(
            type="chars",
            title="Characters",
            help="Every distinct character in the training data, most frequent first. The model can only ever "
            "write characters that are listed here. Rare ones (dashed) are often encoding mistakes." + sampled,
            data={"series": [{**x, "chars": s["chars"]} for x in series]},
        ),
        Panel(
            type="records",
            title="Browse the records",
            data={
                "splits": [{"id": k, "label": SPLIT_LABELS[k], "count": v} for k, v in st["splits"].items()],
                "search": "Search the text…",
            },
        ),
    ]
    return panels


# ==== reading prepared splits for the browser ======================================================

SEARCH_SECONDS = 3.0  # a search through a large split stops after this long and says that there may be more
_STARTS: dict[tuple, np.ndarray] = {}


def _line_starts(path: Path) -> np.ndarray:
    """Where each line of a prepared split begins, found once per version of the file."""
    st = path.stat()
    key = (str(path), st.st_mtime_ns, st.st_size)
    if key not in _STARTS:
        found = [np.zeros(1, dtype=np.int64)]
        base = 0
        with path.open("rb") as f:
            while block := f.read(16 << 20):
                found.append(np.flatnonzero(np.frombuffer(block, dtype=np.uint8) == 10).astype(np.int64) + base + 1)
                base += len(block)
        starts = np.concatenate(found)
        _STARTS.clear()  # one file at a time: the browser shows one split
        _STARTS[key] = starts[starts < st.st_size]
    return _STARTS[key]


def _read_lines(path: Path, starts: np.ndarray) -> list[dict[str, str]]:
    out = []
    with path.open("rb") as f:
        for s in starts.tolist():
            f.seek(s)
            out.append(json.loads(f.readline()))
    return out


def _search(path: Path, needle: str, enough: int) -> tuple[list[int], bool, list[dict[str, str]]]:
    """Line numbers of records containing ``needle`` (case ignored), with the records up to ``enough`` hits.
    Stops early on large files, and then says there may be more."""
    import time

    deadline = time.monotonic() + SEARCH_SECONDS
    hits: list[int] = []
    records: list[dict[str, str]] = []
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            if needle in line.lower():  # cheap test first; the field itself decides
                r = json.loads(line)
                if needle in r[FIELD].lower():
                    hits.append(i)
                    if len(records) < enough:
                        records.append(r)
            if i % 4096 == 0 and time.monotonic() > deadline:
                return hits, True, records
    return hits, False, records


def split_has_columns(path: Path) -> bool:
    with path.open("rb") as f:
        first = f.readline()
    return bool(first.strip()) and "column" in json.loads(first)
