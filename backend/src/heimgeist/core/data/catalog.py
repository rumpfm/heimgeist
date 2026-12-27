"""Built-in example datasets, downloaded on demand into a shared cache."""

from __future__ import annotations

import hashlib
import re
import urllib.request
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel

from heimgeist.core.data.table import Table, build_table
from heimgeist.core.progress import Progress, no_progress


class CatalogEntry(BaseModel):
    id: str
    title: str
    description: str
    url: str
    homepage: str
    license: str
    sha256: str
    size_bytes: int
    file_name: str
    rows: int  # records after reading, before cleaning
    columns: dict[str, str]  # name -> kind, known without downloading
    text_column: str


CATALOG: list[CatalogEntry] = [
    CatalogEntry(
        id="tiny-shakespeare",
        title="Tiny Shakespeare",
        description="All of Shakespeare's plays in one text file (~1 million characters). Each record is one "
        "speech: a speaker's name followed by their lines.",
        url="https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
        homepage="https://github.com/karpathy/char-rnn",
        license="Shakespeare's works are in the public domain; collection by Andrej Karpathy (char-rnn, MIT).",
        sha256="86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed",
        size_bytes=1_115_394,
        file_name="tiny-shakespeare.txt",
        rows=7_222,
        columns={"text": "text"},
        text_column="text",
    ),
]
CATALOG_BY_ID = {e.id: e for e in CATALOG}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cached_path(entry: CatalogEntry, cache_dir: Path) -> Path:
    return cache_dir / "datasets" / entry.file_name


def is_cached(entry: CatalogEntry, cache_dir: Path) -> bool:
    p = cached_path(entry, cache_dir)
    return p.is_file() and p.stat().st_size == entry.size_bytes


def download(entry: CatalogEntry, cache_dir: Path, progress: Progress = no_progress) -> Path:
    """Download into the shared cache (once) and verify the checksum."""
    target = cached_path(entry, cache_dir)
    if target.is_file() and _sha256(target) == entry.sha256:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".part")
    mb = entry.size_bytes / 1e6
    progress(0.0, f"Downloading {entry.title} ({mb:.1f} MB)…")
    with urllib.request.urlopen(entry.url, timeout=60) as resp, tmp.open("wb") as out:
        total = int(resp.headers.get("Content-Length") or entry.size_bytes)
        done = 0
        while chunk := resp.read(1 << 16):
            out.write(chunk)
            done += len(chunk)
            progress(done / total, f"Downloading {entry.title}… {done / 1e6:.1f} / {total / 1e6:.1f} MB")
    if _sha256(tmp) != entry.sha256:
        tmp.unlink()
        raise RuntimeError(f"The download of {entry.title} is corrupt (checksum mismatch). Please try again.")
    tmp.replace(target)
    return target


# ---- readers -------------------------------------------------------------------------------------


def _read_paragraphs(path: Path) -> Table:
    """A plain text file where records are separated by an empty line (Tiny Shakespeare: one speech each)."""
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    records = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    return build_table({"text": records}, "text", infer=False)


READERS: dict[str, Callable[[Path], Table]] = {
    "tiny-shakespeare": _read_paragraphs,
}


def read_entry(entry: CatalogEntry, path: Path) -> Table:
    return READERS[entry.id](path)
