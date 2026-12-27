from pathlib import Path

import numpy as np
import pytest

from heimgeist.core.data.formats import FormatError, detect_format, read_jsonl, split_from_filename


def write(tmp_path: Path, name: str, text: str, encoding: str = "utf-8") -> Path:
    p = tmp_path / name
    p.write_bytes(text.encode(encoding))
    return p


def test_format_from_file_ending():
    assert detect_format(Path("a.jsonl")) == "jsonl" and detect_format(Path("B.JSONL")) == "jsonl"
    assert detect_format(Path("a.csv")) is None
    assert detect_format(Path("a.txt")) is None and detect_format(Path("a.parquet")) is None
    assert detect_format(Path("a.tsv")) is None and detect_format(Path("a.json")) is None


def test_utf8_only(tmp_path):
    t = read_jsonl(write(tmp_path, "bom.jsonl", '﻿{"text": "Äpfel"}\n'))
    assert t.columns == {"text": ["Äpfel"]}
    with pytest.raises(FormatError, match="not UTF-8"):
        read_jsonl(write(tmp_path, "latin.jsonl", '{"text": "Äpfel"}\n', "latin-1"))


def test_jsonl_bad_lines_and_nested(tmp_path):
    t = read_jsonl(write(tmp_path, "d.jsonl", '{"a": "x", "n": 1}\nnot json\n{"a": "y", "meta": {"k": 1}}\n[1]\n'))
    assert t.n_rows == 2 and t.columns["a"] == ["x", "y"]
    assert t.kinds["n"] == "numeric" and np.isnan(t.columns["n"][1])
    assert t.columns["meta"][1] == '{"k": 1}'
    assert any("line 2, 4" in w for w in t.warnings) and any("nested" in w for w in t.warnings)


def test_json_array_is_not_jsonl(tmp_path):
    with pytest.raises(FormatError, match="JSON Lines"):
        read_jsonl(write(tmp_path, "d.jsonl", '[\n{"text": "a"},\n{"text": "b"}\n]\n'))


def test_split_from_file_names():
    names = {"my_train.jsonl": "train", "my-data_valid.jsonl": "valid", "stories_test.jsonl": "test",
             "code_train_part001.jsonl": "train", "stories-test.jsonl": None, "test.jsonl": None,
             "my_dev.jsonl": None, "my_validation.jsonl": None, "latest_notes.jsonl": None}
    assert {n: split_from_filename(Path(n)) for n in names} == names
