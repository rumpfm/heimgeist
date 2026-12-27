"""The settings that define a project's model, locked after its first training.

A project holds one model shape: once a pre-training run of the project has saved a checkpoint, the settings
in ``LOCKED`` (the tokenizer, the width and positions, the layers) stay as that run has them, in every
pre-training run of the project, and the trained tokenizer is not trained again (other data would give other
tokens). A run that wants another shape starts a new project from its settings (see ``api/app.py``, fork).
Annealing and SFT runs take their model over from a checkpoint, so nothing of theirs is locked.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from heimgeist.core import versions
from heimgeist.core.project import Project, ProjectStore

# The fields that change the shape of the weights or the tokens, by step. Dropout, the seed and the precision
# change how a model is trained, not what it is, and stay free.
LOCKED: dict[str, tuple[str, ...]] = {
    "tokenizer": ("algorithm", "vocab_size", "min_frequency", "lowercase", "unicode_normalization"),
    "embeddings": ("d_model", "tie_embeddings", "max_seq_len", "positional_encoding"),
    "architecture": ("n_layers", "n_heads", "activation", "d_ff", "norm", "norm_position", "bias"),
}
TOKENIZER = "tokenizer"


@dataclass
class Lock:
    source: Project  # the first pre-training run of the project that saved a checkpoint
    values: dict[str, dict[str, Any]]  # its values of the locked fields, by step

    def reason(self, project: Project) -> str:
        own = project.id == self.source.id
        return ("Defines the model: fixed since the first training of this project" +
                ("." if own else f" (run “{self.source.name}”)."))


def _has_checkpoint(store: ProjectStore, run: Project) -> bool:
    root = store.root / run.id / versions.VERSIONS_DIR
    return root.is_dir() and any((d / versions.INFO).is_file() for d in root.iterdir() if d.is_dir())


def find(store: ProjectStore, project: Project) -> Lock | None:
    """The lock on this run's model settings, or None while they are free (no training in the project yet,
    or a run that takes its model over from a checkpoint)."""
    if project.kind != "scratch" or not project.umbrella:
        return None
    runs = sorted((r for r in store.runs(project.umbrella) if r.kind == "scratch"), key=lambda r: r.created_at)
    source = next((r for r in runs if _has_checkpoint(store, r)), None)
    if source is None:
        return None
    from heimgeist.steps import STEPS_BY_ID

    values = {}
    for sid, fields in LOCKED.items():
        step = STEPS_BY_ID[sid]
        raw = store.load_step(source.id, sid) or {}
        cfg = step.parse({**step.defaults_for(source.task.type), **raw})[0]
        values[sid] = {f: getattr(cfg, f) for f in fields}
    return Lock(source=source, values=values)


def pin(lock: Lock | None, step_id: str, values: dict[str, Any]) -> dict[str, Any]:
    """The values with the locked fields set to the project's."""
    if lock is None or step_id not in lock.values:
        return values
    return {**values, **lock.values[step_id]}


def changed(lock: Lock | None, step_id: str, values: dict[str, Any]) -> list[str]:
    """The locked fields these values would change."""
    if lock is None or step_id not in lock.values:
        return []
    return [f for f, v in lock.values[step_id].items() if f in values and values[f] != v]
