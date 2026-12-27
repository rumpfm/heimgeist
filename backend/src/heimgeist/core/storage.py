"""How much disk a run, its checkpoints and a project take: the sizes of the files, links not followed."""

from __future__ import annotations

import os
from pathlib import Path

from heimgeist.core import versions


def size(path: Path) -> int:
    """Bytes of a file, or of every file below a folder."""
    try:
        if path.is_symlink():
            return 0
        if path.is_file():
            return path.stat().st_size
    except OSError:
        return 0
    total = 0
    for root, dirs, files in os.walk(path):
        dirs[:] = [d for d in dirs if not os.path.islink(os.path.join(root, d))]
        for f in files:
            try:
                st = os.lstat(os.path.join(root, f))
            except OSError:
                continue
            if not os.path.islink(os.path.join(root, f)):
                total += st.st_size
    return total


def run_usage(run_dir: Path) -> dict[str, int]:
    """A run's disk use: its saved checkpoints, the copies of the uploaded files, what its steps produced
    (prepared data, tokenizer, the current model, …) and the rest (settings)."""
    checkpoints = size(versions.versions_root(run_dir))
    uploads = size(run_dir / "uploads")
    steps = size(run_dir / "artifacts")
    total = size(run_dir)
    return {"total": total, "checkpoints": checkpoints, "uploads": uploads, "steps": steps,
            "other": max(0, total - checkpoints - uploads - steps)}
