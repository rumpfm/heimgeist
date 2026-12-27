"""Projects and their runs.

In the app a *project* has a goal and holds *runs*, each in one phase: pre-training, annealing or SFT. In the
code a run is a ``Project`` (one folder of steps, as before) and a project is an ``Umbrella``::

    <projects_dir>/<run-id>/
        project.json          # name, task, timestamps, its umbrella and phase
        steps/<step-id>.json  # saved config of each step
        uploads/              # data files the user added (copies)
        artifacts/<step-id>/  # outputs of each step
        versions/<number>/    # saved checkpoints (see versions.py)
    <projects_dir>/umbrellas/<umbrella-id>.json   # name, goal, description

Runs stay in their folders when they are grouped, so paths kept by caches and data indexes stay valid.
"""

from __future__ import annotations

import contextlib
import json
import re
import shutil
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from heimgeist.core.tasks import TaskType


class Task(BaseModel):
    type: TaskType = "text_completion"

    @model_validator(mode="before")
    @classmethod
    def _migrate(cls, data: Any) -> Any:
        # Older projects may have another task (translation, seq2seq, forecasting); those tasks were removed
        # for now, so such projects open as text projects (settings that do not apply are ignored).
        if isinstance(data, dict) and data.get("type") != "text_completion":
            return {"type": "text_completion"}
        return data


ProjectKind = Literal["scratch", "finetune"]
Phase = Literal["pretraining", "annealing", "sft"]
PHASES: tuple[Phase, ...] = ("pretraining", "annealing", "sft")
# The phases a run may start from: annealing continues pre-training or another annealing; SFT may follow any.
BASE_PHASES: dict[Phase, tuple[Phase, ...]] = {
    "pretraining": (),
    "annealing": ("pretraining", "annealing"),
    "sft": ("pretraining", "annealing", "sft"),
}
PHASE_NAMES: dict[str, str] = {"pretraining": "Pre-training", "annealing": "Annealing", "sft": "SFT"}


def kind_of(phase: Phase) -> ProjectKind:
    """Pre-training builds a model from scratch; the later phases continue one (the fine-tune machinery)."""
    return "scratch" if phase == "pretraining" else "finetune"


class Project(BaseModel):
    id: str
    name: str
    task: Task = Field(default_factory=Task)
    kind: ProjectKind = "scratch"  # train a new model, or fine-tune one trained before
    based_on: str | None = None  # fine-tuning: name of the base model, once it is chosen or taken over
    umbrella: str | None = None  # the project (in the app's words) this run belongs to
    phase: Phase | None = None  # its phase in that project; set for every run once grouped
    trained: bool = False  # has a trained model that can be fine-tuned; filled in when listed, never stored
    created_at: datetime
    updated_at: datetime


class Umbrella(BaseModel):
    """What the app calls a project: one goal, reached through runs of pre-training, annealing and SFT."""

    id: str
    name: str
    goal: str = ""
    description: str = ""
    created_at: datetime
    updated_at: datetime


class ProjectNotFound(KeyError):
    pass


class UmbrellaNotFound(KeyError):
    pass


def _slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return s[:40] or "project"


UMBRELLAS_DIR = "umbrellas"


class ProjectStore:
    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def _dir(self, project_id: str) -> Path:
        if not re.fullmatch(r"[a-z0-9-]+", project_id):
            raise ProjectNotFound(project_id)
        d = self.root / project_id
        if not (d / "project.json").is_file():
            raise ProjectNotFound(project_id)
        return d

    def list(self) -> list[Project]:
        projects = [
            Project.model_validate_json(p.read_text())
            for p in self.root.glob("*/project.json")
        ]
        return sorted(projects, key=lambda p: p.updated_at, reverse=True)

    def create(self, name: str, task: Task | None = None, kind: ProjectKind = "scratch",
               based_on: str | None = None, umbrella: str | None = None, phase: Phase | None = None) -> Project:
        now = datetime.now(UTC)
        project = Project(
            id=f"{_slug(name)}-{uuid.uuid4().hex[:6]}",
            name=name.strip() or "Untitled",
            task=task or Task(),
            kind=kind_of(phase) if phase else kind,
            based_on=based_on,
            umbrella=umbrella,
            phase=phase,
            created_at=now,
            updated_at=now,
        )
        d = self.root / project.id
        (d / "steps").mkdir(parents=True)
        (d / "artifacts").mkdir()
        self._write_project(d, project)
        return project

    def get(self, project_id: str) -> Project:
        return Project.model_validate_json((self._dir(project_id) / "project.json").read_text())

    def load_step(self, project_id: str, step_id: str) -> dict[str, Any] | None:
        f = self._dir(project_id) / "steps" / f"{step_id}.json"
        return json.loads(f.read_text()) if f.is_file() else None

    def save_step(self, project_id: str, step_id: str, values: dict[str, Any]) -> None:
        d = self._dir(project_id)
        (d / "steps" / f"{step_id}.json").write_text(json.dumps(values, indent=2))
        project = self.get(project_id)
        project.updated_at = datetime.now(UTC)
        self._write_project(d, project)
        self.touch_umbrella(project.umbrella)

    def update(self, project_id: str, **fields: Any) -> Project:
        """Change stored fields of a run (its name, umbrella or phase)."""
        d = self._dir(project_id)
        project = self.get(project_id).model_copy(update=fields)
        if "updated_at" not in fields:
            project.updated_at = datetime.now(UTC)
        self._write_project(d, project)
        return project

    def delete(self, project_id: str) -> None:
        """Remove the project folder with everything in it. There is no undo."""
        shutil.rmtree(self._dir(project_id))

    def uploads_dir(self, project_id: str) -> Path:
        d = self._dir(project_id) / "uploads"
        d.mkdir(exist_ok=True)
        return d

    def artifacts_root(self, project_id: str) -> Path:
        return self._dir(project_id) / "artifacts"

    def artifacts_dir(self, project_id: str, step_id: str) -> Path:
        d = self.artifacts_root(project_id) / step_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    # ---- umbrellas: what the app calls projects -------------------------------------------------------

    @property
    def umbrellas_root(self) -> Path:
        d = self.root / UMBRELLAS_DIR
        d.mkdir(exist_ok=True)
        return d

    def _umbrella_file(self, umbrella_id: str) -> Path:
        f = self.umbrellas_root / f"{umbrella_id}.json"
        if not re.fullmatch(r"[a-z0-9-]+", umbrella_id) or not f.is_file():
            raise UmbrellaNotFound(umbrella_id)
        return f

    def umbrellas(self) -> list[Umbrella]:
        found = [Umbrella.model_validate_json(f.read_text()) for f in self.umbrellas_root.glob("*.json")]
        return sorted(found, key=lambda u: u.updated_at, reverse=True)

    def umbrella(self, umbrella_id: str) -> Umbrella:
        return Umbrella.model_validate_json(self._umbrella_file(umbrella_id).read_text())

    def create_umbrella(self, name: str, goal: str = "", description: str = "") -> Umbrella:
        now = datetime.now(UTC)
        u = Umbrella(id=f"{_slug(name)}-{uuid.uuid4().hex[:6]}", name=name.strip() or "Untitled",
                     goal=goal.strip(), description=description.strip(), created_at=now, updated_at=now)
        self._write_umbrella(u)
        return u

    def update_umbrella(self, umbrella_id: str, **fields: Any) -> Umbrella:
        u = self.umbrella(umbrella_id).model_copy(update=fields)
        u.updated_at = datetime.now(UTC)
        self._write_umbrella(u)
        return u

    def touch_umbrella(self, umbrella_id: str | None) -> None:
        if umbrella_id:
            with contextlib.suppress(UmbrellaNotFound):
                self.update_umbrella(umbrella_id)

    def runs(self, umbrella_id: str) -> list[Project]:
        return [p for p in self.list() if p.umbrella == umbrella_id]

    def delete_umbrella(self, umbrella_id: str) -> None:
        """Remove a project with all its runs. There is no undo."""
        f = self._umbrella_file(umbrella_id)
        for run in self.runs(umbrella_id):
            self.delete(run.id)
        f.unlink()

    def _write_umbrella(self, u: Umbrella) -> None:
        f = self.umbrellas_root / f"{u.id}.json"
        part = f.with_suffix(".part")
        part.write_text(u.model_dump_json(indent=2))
        part.replace(f)

    @staticmethod
    def _write_project(d: Path, project: Project) -> None:
        (d / "project.json").write_text(project.model_dump_json(indent=2, exclude={"trained"}))
