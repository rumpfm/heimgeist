"""Saved versions of a project's trained model.

Every finished training run is saved as a version, and a run over several epochs also saves a snapshot after
each epoch but the last. A version holds everything needed to go back to it or to fine-tune from it, even after
the project trained again or its tokenizer changed::

    <project>/versions/<number>/
        model.pt        # the weights
        training.json   # as the Training step writes it (for a snapshot: the history up to the snapshot)
        tokenizer/      # the tokenizer the model was trained with (manifest and its files)
        version.json    # what it is: when, which run, which step and epoch, base, data, settings, results;
                        # kept_step: the step the weights come from when Keep the best set them back

Versions live outside ``artifacts/``, so discarding the trained model or resetting a fine-tune to its base
never removes them. ``artifacts/training/version.json`` names the version the current model is.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

VERSIONS_DIR = "versions"
INFO = "version.json"
CURRENT = "version.json"  # in artifacts/training: {"id": ...} of the version the current model is
TOKENIZER_DIR = "tokenizer"
MANIFEST = "tokenizer.json"
_ID = re.compile(r"\d{4,}")


class VersionNotFound(KeyError):
    pass


def versions_root(project_dir: Path) -> Path:
    return project_dir / VERSIONS_DIR


def _dir(project_dir: Path, vid: str) -> Path:
    if not _ID.fullmatch(vid):
        raise VersionNotFound(vid)
    d = versions_root(project_dir) / vid
    if not (d / INFO).is_file():
        raise VersionNotFound(vid)
    return d


def version_dir(project_dir: Path, vid: str) -> Path:
    """The folder of a saved version. Raises VersionNotFound."""
    return _dir(project_dir, vid)


def _next_id(project_dir: Path) -> str:
    root = versions_root(project_dir)
    numbers = [int(d.name) for d in root.iterdir() if d.is_dir() and _ID.fullmatch(d.name)] if root.is_dir() else []
    return f"{max(numbers, default=0) + 1:04d}"


def _copy_tokenizer(src: Path, dest: Path) -> None:
    manifest = json.loads((src / MANIFEST).read_text())
    dest.mkdir(parents=True)
    shutil.copyfile(src / MANIFEST, dest / MANIFEST)
    for t in manifest["tokenizers"].values():
        shutil.copyfile(src / t["file"], dest / t["file"])


def save(project_dir: Path, *, model_file: Path, training: dict[str, Any], tokenizer_dir: Path,
         info: dict[str, Any]) -> dict[str, Any]:
    """Save a version: copy the weights and the tokenizer, write training.json and version.json. The version
    appears only once it is complete, so a crash never leaves half a version."""
    root = versions_root(project_dir)
    root.mkdir(exist_ok=True)
    vid = _next_id(project_dir)
    tmp = root / f".{vid}.part"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    try:
        shutil.copyfile(model_file, tmp / "model.pt")
        (tmp / "training.json").write_text(json.dumps(training, ensure_ascii=False))
        _copy_tokenizer(tokenizer_dir, tmp / TOKENIZER_DIR)
        entry = {"id": vid, "number": int(vid), "name": "", "created_at": datetime.now(UTC).isoformat(),
                 "results": {}, **info}
        (tmp / INFO).write_text(json.dumps(entry, indent=2, ensure_ascii=False))
        os.replace(tmp, root / vid)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return entry


def read(project_dir: Path, vid: str) -> dict[str, Any]:
    return json.loads((_dir(project_dir, vid) / INFO).read_text())


def _write(project_dir: Path, vid: str, entry: dict[str, Any]) -> None:
    f = _dir(project_dir, vid) / INFO
    part = f.with_suffix(".part")
    part.write_text(json.dumps(entry, indent=2, ensure_ascii=False))
    os.replace(part, f)


def current_id(project_dir: Path) -> str | None:
    """The version the project's current trained model is, if it is one."""
    f = project_dir / "artifacts" / "training" / CURRENT
    if not f.is_file():
        return None
    vid = json.loads(f.read_text()).get("id")
    return vid if isinstance(vid, str) and (versions_root(project_dir) / vid / INFO).is_file() else None


def sync_current(project_dir: Path) -> None:
    """Note on the current version when its training finished: the Training step saves the version before the
    run ends, so the finish time is only known afterwards. Restoring the version brings it back, so a
    measurement of the same model stays valid."""
    vid = current_id(project_dir)
    meta = project_dir / "artifacts" / "training" / "meta.json"
    if vid is None or not meta.is_file():
        return
    entry = read(project_dir, vid)
    if entry.get("trained_at") is None:
        m = json.loads(meta.read_text())
        entry["trained_at"] = m["finished_at"]
        entry["signature"] = m["config"]
        entry["inputs"] = m.get("inputs", {})
        _write(project_dir, vid, entry)


def adopt_current(project_dir: Path) -> None:
    """Save the current trained model as a version if it is none: a model trained before Heimgeist saved
    versions. Afterwards every trained model of the project is a version."""
    train_dir = project_dir / "artifacts" / "training"
    files = [train_dir / n for n in ("model.pt", "training.json", "meta.json")]
    if (train_dir / CURRENT).is_file() or not all(f.is_file() for f in files):
        return
    artifacts = project_dir / "artifacts"
    tok_dir = artifacts / "base" if (artifacts / "base" / MANIFEST).is_file() else artifacts / "tokenizer"
    if not (tok_dir / MANIFEST).is_file():
        return
    training = json.loads((train_dir / "training.json").read_text())
    meta = json.loads((train_dir / "meta.json").read_text())
    h = training["history"]
    evals = h.get("evals") or []
    kept = next((e for e in evals if e["step"] == h.get("best_step")), None) if h.get("restored_best") else None
    last = kept or (evals[-1] if evals else None)
    entry = save(project_dir, model_file=train_dir / "model.pt", training=training, tokenizer_dir=tok_dir, info={
        "kind": "stopped" if h.get("stopped_early") else "final",
        "run": None, "step": h["steps_done"], "steps": training["train_config"]["steps"],
        "tokens_seen": h["tokens_seen"], "valid_loss": last["valid"] if last else None,
        "kept_step": kept["step"] if kept else None,
        "base": (training.get("finetune") or {}).get("base"),
        "settings": (meta.get("config") or {}).get("training"),
        "trained_at": meta["finished_at"], "signature": meta.get("config"), "inputs": meta.get("inputs", {}),
        "duration_s": meta.get("duration_s"),
    })
    (train_dir / CURRENT).write_text(json.dumps({"id": entry["id"]}))


def _note_kept(project_dir: Path, entry: dict[str, Any]) -> dict[str, Any]:
    """A version saved before ``kept_step`` existed: if Keep the best set its weights back to an earlier
    measurement, take that step and its loss from its training log, once."""
    if "kept_step" in entry:
        return entry
    log = versions_root(project_dir) / entry["id"] / "training.json"
    try:
        h = json.loads(log.read_text())["history"]
    except (OSError, ValueError, KeyError):
        return entry
    kept = next((e for e in h.get("evals") or [] if e["step"] == h.get("best_step")), None) \
        if h.get("restored_best") else None
    entry["kept_step"] = kept["step"] if kept else None
    if kept:
        entry["valid_loss"] = kept["valid"]
    _write(project_dir, entry["id"], entry)
    return entry


def listing(project_dir: Path) -> list[dict[str, Any]]:
    """All versions, newest first, each marked whether it is the current model."""
    adopt_current(project_dir)
    root = versions_root(project_dir)
    if not root.is_dir():
        return []
    sync_current(project_dir)
    current = current_id(project_dir)
    out = []
    for d in root.iterdir():
        if d.is_dir() and _ID.fullmatch(d.name) and (d / INFO).is_file():
            entry = _note_kept(project_dir, json.loads((d / INFO).read_text()))
            entry["current"] = d.name == current
            out.append(entry)
    return sorted(out, key=lambda e: e["number"], reverse=True)


def rename(project_dir: Path, vid: str, name: str) -> dict[str, Any]:
    entry = read(project_dir, vid)
    entry["name"] = name.strip()[:100]
    _write(project_dir, vid, entry)
    return entry


def record_results(project_dir: Path, vid: str, results: dict[str, Any]) -> None:
    """Keep measurements of a version (its test-set scores) with it."""
    try:
        entry = read(project_dir, vid)
    except VersionNotFound:
        return
    entry["results"] = {**entry.get("results", {}), **results}
    _write(project_dir, vid, entry)


def delete(project_dir: Path, vid: str) -> None:
    shutil.rmtree(_dir(project_dir, vid))


def restore(project_dir: Path, vid: str) -> dict[str, Any]:
    """Make a version the project's current model again: its weights, training record and training settings.
    What was the current model stays saved as its own version, so nothing is lost."""
    d = _dir(project_dir, vid)
    adopt_current(project_dir)
    sync_current(project_dir)
    entry = json.loads((d / INFO).read_text())
    artifacts = project_dir / "artifacts"
    final = artifacts / "training"
    tmp = artifacts / ".training.restore"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    try:
        shutil.copyfile(d / "model.pt", tmp / "model.pt")
        shutil.copyfile(d / "training.json", tmp / "training.json")
        (tmp / CURRENT).write_text(json.dumps({"id": vid}))
        (tmp / "meta.json").write_text(json.dumps({
            "config": entry.get("signature"),
            "inputs": entry.get("inputs", {}),
            "finished_at": entry.get("trained_at") or entry["created_at"],
            "duration_s": entry.get("duration_s"),
        }, indent=2))
        old = artifacts / ".training.old"
        shutil.rmtree(old, ignore_errors=True)
        if final.exists():
            final.rename(old)
        tmp.rename(final)
        shutil.rmtree(old, ignore_errors=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if entry.get("settings") is not None:
        (project_dir / "steps" / "training.json").write_text(json.dumps(entry["settings"], indent=2))
    return entry


def config_line(mc: dict[str, Any] | None) -> str | None:
    """A model config in one line: '6 layers · 512 wide · 8 heads · 8,192 tokens · 256 context'."""
    if not mc or "d_model" not in mc:
        return None
    return (f"{mc['n_layers']} layers · {mc['d_model']} wide · {mc['n_heads']} heads · "
            f"{mc['vocab_size']:,} tokens · {mc['max_seq_len']:,} context")


def config_of(project_dir: Path, vid: str) -> str | None:
    """The model of a version in one line, from its own training record."""
    try:
        mc = json.loads((_dir(project_dir, vid) / "training.json").read_text()).get("model_config")
    except (OSError, ValueError, VersionNotFound):
        return None
    return config_line(mc)


def label(entry: dict[str, Any]) -> str:
    """How a version is called where it is listed: its name, else what it is."""
    if entry.get("name"):
        return f"v{entry['number']} · {entry['name']}"
    return f"v{entry['number']} · {describe(entry)}"


def describe(entry: dict[str, Any]) -> str:
    step, steps = entry.get("step", 0), entry.get("steps", 0)
    if entry.get("kind") == "epoch":
        return f"epoch {entry['epoch']} of {entry['epochs']} (step {step:,})"
    kept = f" · kept step {entry['kept_step']:,}" if entry.get("kept_step") is not None else ""
    if entry.get("kind") == "stopped":
        return f"stopped at step {step:,} of {steps:,}{kept}"
    return f"finished, {step:,} steps{kept}"
