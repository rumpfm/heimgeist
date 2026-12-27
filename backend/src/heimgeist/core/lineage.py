"""How the runs of a project hang together: which checkpoint each run started from.

A run in annealing or SFT starts from a checkpoint (a saved version) of another run, named in its
``artifacts/base/base.json`` and, for versions saved since, in each version's ``from``. From those links the
project overview draws its graph: one node per run, holding its checkpoints, and an edge from the checkpoint a
run started from.

Runs made before projects existed are grouped here, once: a run trained from scratch becomes the pre-training
run of a new project named after it, and every run that started from it (directly or through others) joins
that project. Its phase is read from its data: conversations or questions and answers are SFT, plain text is
annealing.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from heimgeist.core import storage, versions
from heimgeist.core.project import BASE_PHASES, PHASE_NAMES, Phase, Project, ProjectStore

BASE_INFO = Path("artifacts") / "base" / "base.json"
CHAT_SHAPES = ("conversations", "pairs")


def _read(f: Path) -> dict[str, Any] | None:
    try:
        return json.loads(f.read_text())
    except (OSError, ValueError):
        return None


def base_of(run_dir: Path) -> dict[str, Any] | None:
    """What a run took over as its base (base.json), if it took one over."""
    return _read(run_dir / BASE_INFO)


def _at(entry: dict[str, Any]) -> str:
    return entry.get("trained_at") or entry["created_at"]


def resolve_version(base_dir: Path, version: str | None, taken_at: str | None) -> str | None:
    """The version a run started from. Runs that took over a project's current model before versions were
    named in base.json: the last version trained by then, else the first one."""
    if version:
        return version
    saved = sorted((e for e in _listing(base_dir)), key=_at)
    if not saved:
        return None
    before = [e for e in saved if taken_at is None or _at(e) <= taken_at]
    return (before[-1] if before else saved[0])["id"]


def _listing(run_dir: Path) -> list[dict[str, Any]]:
    root = versions.versions_root(run_dir)
    if not root.is_dir():
        return []
    return [e for e in (_read(d / versions.INFO) for d in root.iterdir() if d.is_dir()) if e]


def start_of(run_dir: Path) -> dict[str, str | None] | None:
    """{run, version} of the checkpoint a run started from, if it started from a run on this computer."""
    base = base_of(run_dir)
    if not base:  # not taken over yet: the checkpoint chosen on the Base model step
        chosen = _read(run_dir / "steps" / "base.json") or {}
        if chosen.get("source", "project") != "project" or not chosen.get("project"):
            return None
        pid, _, vid = str(chosen.get("version") or "").partition(":")
        return {"run": chosen["project"], "version": vid if pid == chosen["project"] and vid else
                resolve_version(run_dir.parent / chosen["project"], None, None)}
    if base.get("source") != "project" or not base.get("project_id"):
        return None
    meta = _read(run_dir / "artifacts" / "base" / "meta.json") or {}
    base_dir = run_dir.parent / base["project_id"]
    return {"run": base["project_id"],
            "version": resolve_version(base_dir, base.get("version"), meta.get("finished_at"))}


def guess_phase(run_dir: Path, project: Project) -> Phase:
    """The phase of a run made before phases existed."""
    if project.kind == "scratch":
        return "pretraining"
    data = _read(run_dir / "steps" / "data.json") or {}
    training = _read(run_dir / "artifacts" / "training" / "training.json") or {}
    stats = _read(run_dir / "artifacts" / "data" / "dataset.json") or {}
    if data.get("shape") in CHAT_SHAPES or stats.get("shape") in CHAT_SHAPES or training.get("conversation"):
        return "sft"
    return "annealing"


def group_runs(store: ProjectStore) -> None:
    """Give every run a project and a phase (see the module docstring). Runs already grouped stay as they are."""
    runs = {p.id: p for p in store.list()}
    known = {u.id for u in store.umbrellas()}
    for rid in list(runs):
        run = runs[rid]  # as grouped so far: a run may have joined a project as the base of another
        if run.umbrella in known and run.phase:
            continue
        chain, cur = [run], run
        while cur.umbrella not in known:
            start = start_of(store.root / cur.id)
            parent = runs.get(start["run"] or "") if start else None
            if parent is None or parent in chain:
                break
            chain.append(parent)
            cur = parent
        umbrella = cur.umbrella if cur.umbrella in known else None
        if umbrella is None:
            umbrella = store.create_umbrella(cur.name).id
            known.add(umbrella)
        for r in chain:
            if r.umbrella in known and r.phase:
                continue
            phase = r.phase or guess_phase(store.root / r.id, r)
            runs[r.id] = store.update(r.id, umbrella=umbrella, phase=phase, updated_at=r.updated_at)


# ==== the graph =====================================================================================


@lru_cache(maxsize=256)
def _training(path: str, mtime: float) -> dict[str, Any] | None:
    return _read(Path(path))


def _model(vdir: Path) -> dict[str, Any] | None:
    from heimgeist.steps.base_model import _n_params  # the model code is heavy: only when a graph is drawn

    f = vdir / "training.json"
    if not f.is_file():
        return None
    t = _training(str(f), f.stat().st_mtime) or {}
    mc, tc = t.get("model_config") or {}, t.get("train_config") or {}
    manifest = _read(vdir / versions.TOKENIZER_DIR / versions.MANIFEST) or {}
    ft = t.get("finetune") or {}
    return {
        "params": ft.get("total") or (_n_params(json.dumps(mc)) if mc else None),
        "trainable": ft.get("trainable"),
        "vocab_size": mc.get("vocab_size"), "d_model": mc.get("d_model"), "n_layers": mc.get("n_layers"),
        "n_heads": mc.get("n_heads"), "context": mc.get("max_seq_len"),
        "tokenizer": manifest.get("algorithm"), "specials": manifest.get("specials") or [],
        "training": {k: tc.get(k) for k in ("learning_rate", "schedule", "min_lr_ratio", "warmup_steps",
                                            "batch_size", "accumulation", "seq_len", "optimizer",
                                            "replay_fraction", "precision")},
        "method": ft.get("method"),
        "train_tokens": t.get("train_tokens"), "valid_tokens": t.get("valid_tokens"),
    }


model_summary = _model  # for the chat window's list of checkpoints


def _available(run_dir: Path, entry: dict[str, Any]) -> dict[str, Any] | None:
    """How much data the run had when this checkpoint was trained: kept with the version since it is saved
    there, else read from the run's prepared data if that has not changed since."""
    data = entry.get("data") or {}
    if data.get("available"):
        return data["available"]
    meta = _read(run_dir / "artifacts" / "data" / "meta.json") or {}
    if not meta or meta.get("finished_at") != (entry.get("inputs") or {}).get("data"):
        return None
    return data_available(run_dir / "artifacts" / "data")


def data_available(data_dir: Path) -> dict[str, Any] | None:
    """Lines per split, words and characters of a run's prepared data (the Data step's output)."""
    ds = _read(data_dir / "dataset.json")
    if not ds:
        return None
    words = (_read(data_dir / "stats.json") or {}).get("words") or {}
    funnel = ((_read(data_dir / "stats.json") or {}).get("funnel") or {})
    return {"lines": ds.get("splits") or {}, "shape": ds.get("shape"), "words": words.get("words"),
            "characters": words.get("characters"), "read": funnel.get("start")}


def checkpoint(run_dir: Path, entry: dict[str, Any], start: dict[str, Any] | None) -> dict[str, Any]:
    data = entry.get("data") or {}
    model = _model(run_dir / versions.VERSIONS_DIR / entry["id"])
    uploads = run_dir / "uploads"
    files = [f for f in (data.get("files") or []) if f]
    return {
        "id": entry["id"], "number": entry["number"], "name": entry.get("name") or "",
        "label": versions.label(entry), "description": versions.describe(entry),
        "kind": entry.get("kind"), "epoch": entry.get("epoch"), "epochs": entry.get("epochs"),
        "step": entry.get("step"), "steps": entry.get("steps"), "tokens_seen": entry.get("tokens_seen"),
        "valid_loss": entry.get("valid_loss"), "results": entry.get("results") or {},
        "created_at": entry["created_at"], "trained_at": entry.get("trained_at"),
        "duration_s": entry.get("duration_s"), "current": bool(entry.get("current")),
        "size": storage.size(run_dir / versions.VERSIONS_DIR / entry["id"]),
        "from": entry.get("from") or start,
        "data": {
            "files": [{"name": f, "size": (uploads / f).stat().st_size if (uploads / f).is_file() else None}
                      for f in files],
            "train_tokens": data.get("train_tokens") or (model or {}).get("train_tokens"),
            "available": _available(run_dir, entry),
        },
        "model": model,
    }


def tokenizer_of(run_dir: Path) -> dict[str, Any] | None:
    """The run's tokenizer as its Tokenizer step built it (or took it over): kind, vocabulary and how many
    characters a token holds on the training text. None before the step ran."""
    tok = run_dir / "artifacts" / "tokenizer"
    stats = _read(tok / "stats.json") or {}
    config = (_read(tok / "meta.json") or {}).get("config") or {}
    if not stats and not config:
        return None
    groups = stats.get("groups") or []
    train = [f.get("train") or {} for f in (stats.get("per_field") or {}).values()]
    chars, tokens = sum(t.get("chars") or 0 for t in train), sum(t.get("tokens") or 0 for t in train)
    return {
        "algorithm": stats.get("algorithm") or config.get("algorithm"),
        "vocab_size": sum(g.get("vocab_size") or 0 for g in groups) or config.get("vocab_size"),
        "tokenizers": len(groups) or 1,
        "lowercase": config.get("lowercase"),
        "chars_per_token": round(chars / tokens, 2) if chars and tokens else None,
    }


def graph(store: ProjectStore, umbrella_id: str) -> list[dict[str, Any]]:
    """The runs of a project, each with its checkpoints (newest first) and where it started from."""
    out = []
    for run in store.runs(umbrella_id):
        d = store.root / run.id
        start = start_of(d)
        base = base_of(d)
        entries = versions.listing(d)
        out.append({
            "id": run.id, "name": run.name, "phase": run.phase, "kind": run.kind,
            "created_at": run.created_at.isoformat(), "updated_at": run.updated_at.isoformat(),
            "start": start, "base_name": base.get("name") if base else None,
            "checkpoints": [checkpoint(d, e, start) for e in entries],
            "storage": storage.run_usage(d),
            "tokenizer": tokenizer_of(d),
        })
    return sorted(out, key=lambda r: r["created_at"])


def check_start(phase: Phase, base: Project) -> str | None:
    """Why a run of this phase may not start from that run, or None."""
    if base.phase not in BASE_PHASES[phase]:
        allowed = " or ".join(PHASE_NAMES[p] for p in BASE_PHASES[phase]) or "nothing"
        return f"{PHASE_NAMES[phase]} starts from a checkpoint of {allowed}, not of {PHASE_NAMES[base.phase or 'sft']}."
    return None
