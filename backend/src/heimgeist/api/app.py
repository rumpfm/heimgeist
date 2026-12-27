from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
from collections.abc import AsyncIterator, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import iterate_in_threadpool

from heimgeist import __version__, settings
from heimgeist.api import plugins as plugin_routes
from heimgeist.core import chat, inspector, package, pyrun, storage, telemetry, versions
from heimgeist.core.data.index import INDEX_DIR
from heimgeist.core.jobs import Job, JobBusy, JobManager
from heimgeist.core.lineage import check_start, checkpoint, graph, group_runs, start_of
from heimgeist.core.project import (
    PHASE_NAMES,
    Phase,
    Project,
    ProjectKind,
    ProjectNotFound,
    ProjectStore,
    Task,
    Umbrella,
    UmbrellaNotFound,
)
from heimgeist.core.tasks import TASKS, TaskInfo, TaskType
from heimgeist.remote import session as rsession
from heimgeist.steps import STEPS, STEPS_BY_ID, Step, model_lock, steps_for
from heimgeist.steps import training as training_step
from heimgeist.steps.base import (
    Finding,
    Metric,
    Option,
    Panel,
    Recommendation,
    StepConfig,
    StepContext,
    SubstepState,
)
from heimgeist.steps.base_model import BaseModelConfig, trained_model, version_value
from heimgeist.steps.runner import RunState, run_state, start_run
from heimgeist.steps.training import CHECKPOINTS


class StepInfo(BaseModel):
    id: str
    title: str
    summary: str
    milestone: str
    implemented: bool
    tasks: list[str] | None
    kinds: list[str] | None
    runnable: bool
    run_label: str
    rerun_label: str | None
    stale_hint: str
    stale_warns: bool
    summary_page: bool
    monitored: bool  # its results and live progress are in the Training Monitor
    cancel_label: str
    config_schema: dict[str, Any] | None


class Reading(BaseModel):
    message: str
    progress: float | None = None


class StepEvaluation(BaseModel):
    step_id: str
    values: dict[str, Any] | None
    saved: bool
    findings: list[Finding]
    recommendations: list[Recommendation]
    metrics: list[Metric]
    defaults: dict[str, Any] | None = None  # the task's default values ("Reset to defaults")
    options: dict[str, list[Option]] = {}
    disabled: dict[str, str] = {}  # fields greyed out, with the reason
    hidden: list[str] = []  # fields not shown for this run: there is nothing to choose
    guide: list[Panel] = []
    run: RunState | None = None
    report: list[Panel] = []
    substeps: list[SubstepState] = []
    reading: Reading | None = None  # background work the page waits for; it asks again while this is set
    locked: dict[str, str] = {}  # fields that define the model, fixed since the project's first training: why
    run_locked: str | None = None  # why the step cannot run again (the tokenizer, fixed with the model)


class StepStatus(BaseModel):
    id: str
    implemented: bool
    saved: bool
    errors: int
    warnings: int
    run_status: str | None = None


class ProjectDetail(BaseModel):
    project: Project
    steps: list[StepStatus]
    umbrella: Umbrella | None = None  # the project (in the app's words) the run belongs to


class PythonCode(BaseModel):
    code: str = Field(max_length=200_000)


class UmbrellaSummary(BaseModel):
    umbrella: Umbrella
    runs: dict[str, int]  # per phase
    checkpoints: dict[str, int]  # per phase
    storage: int  # bytes on disk, all runs together


class UmbrellaDetail(BaseModel):
    umbrella: Umbrella
    runs: list[dict[str, Any]]  # see core/lineage.graph


class CreateUmbrella(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    goal: str = Field(default="", max_length=300)
    description: str = Field(default="", max_length=4000)


class UmbrellaChange(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=100)
    goal: str | None = Field(default=None, max_length=300)
    description: str | None = Field(default=None, max_length=4000)


class Checkpoint(BaseModel):
    run: str
    version: str | None = None  # the run's current model if not given


class CreateRun(BaseModel):
    phase: Phase
    name: str | None = Field(default=None, min_length=1, max_length=100)
    start: Checkpoint | None = None  # annealing and SFT: the checkpoint to start from


class RunChange(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=100)
    phase: Phase | None = None


class CreateProject(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    task: TaskType = "text_completion"
    kind: ProjectKind = "scratch"
    umbrella: str | None = None  # the project to add the run to; a new one if not given
    phase: Phase | None = None  # its phase there: pre-training for a model from scratch, else SFT if not given


class FineTuneFrom(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=100)
    version: str | None = None  # a saved version to start from; the current model if not given
    phase: Phase = "sft"


class VersionInfo(BaseModel):
    """A saved version of a project's trained model (see core/versions.py)."""

    id: str
    number: int
    name: str
    label: str
    description: str
    kind: str
    created_at: str
    trained_at: str | None = None
    run: str | None = None
    step: int
    steps: int
    epoch: int | None = None
    epochs: int | None = None
    kept_step: int | None = None  # Keep the best set the weights back to this step's measurement
    tokens_seen: int | None = None
    valid_loss: float | None = None
    base: str | None = None
    lineage: list[str] = []
    data: dict[str, Any] | None = None
    results: dict[str, Any] = {}
    current: bool = False
    config: str | None = None  # the model in one line (layers, width, heads, vocabulary, context)


class ForkRun(BaseModel):
    """A new project from a run's settings, with a change to its locked model settings."""

    name: str = Field(min_length=1, max_length=100)
    step: str
    values: dict[str, Any]  # the fields of that step to change


class VersionName(BaseModel):
    name: str = Field(max_length=100)


class UploadedFile(BaseModel):
    name: str
    size: int


class StepValues(BaseModel):
    values: dict[str, Any]


class DraftValues(StepValues):
    save: bool = False  # also save the values if they are valid (the GUI saves as the user edits)


def safe_filename(name: str) -> str:
    """Keep only the base name and harmless characters."""
    base = Path(name.replace("\\", "/")).name
    cleaned = "".join(c if c.isalnum() or c in "._- ()" else "_" for c in base).strip(" .")
    if not cleaned:
        raise HTTPException(400, "Invalid file name")
    return cleaned


def create_app(store: ProjectStore, frontend_dist: Path | None = None, cache_dir: Path | None = None,
               jobs: JobManager | None = None) -> FastAPI:
    app = FastAPI(title="Heimgeist", version=__version__)
    jobs = jobs or JobManager()
    cache = cache_dir or settings.cache_dir()
    app.state.jobs = jobs
    app.state.projects_root = store.root
    group_runs(store)  # runs made before projects existed join one (see core/lineage.py)

    def get_project(pid: str) -> Project:
        try:
            return store.get(pid)
        except ProjectNotFound:
            raise HTTPException(404, f"Project '{pid}' not found") from None

    def get_step(sid: str) -> Step:
        step = STEPS_BY_ID.get(sid)
        if step is None:
            raise HTTPException(404, f"Step '{sid}' not found")
        return step

    def get_umbrella(uid: str) -> Umbrella:
        try:
            return store.umbrella(uid)
        except UmbrellaNotFound:
            raise HTTPException(404, f"Project '{uid}' not found") from None

    def context(project: Project) -> StepContext:
        """Effective configs of the task's steps: saved values on top of the task's defaults."""
        task = project.task.type
        lock = model_lock.find(store, project)
        configs: dict[str, StepConfig] = {}
        for step in steps_for(project):
            if not step.implemented:
                continue
            raw = model_lock.pin(lock, step.id, store.load_step(project.id, step.id) or {})
            configs[step.id] = step.parse({**step.defaults_for(task), **raw})[0]
        return StepContext(
            model_locked=lock is not None,
            project=project,
            configs=configs,
            uploads_dir=store.uploads_dir(project.id),
            cache_dir=cache,
            artifacts_dir=store.artifacts_root(project.id),
            projects_root=store.root,
        )

    def evaluate(project: Project, step: Step, raw: dict[str, Any] | None, saved: bool) -> StepEvaluation:
        if not step.implemented:
            return StepEvaluation(step_id=step.id, values=None, saved=False,
                                  findings=[], recommendations=[], metrics=[])
        ctx = context(project)
        lock = model_lock.find(store, project)
        if raw is None:
            cfg, parse_findings = ctx.configs[step.id], []
        else:
            raw = model_lock.pin(lock, step.id, raw)
            cfg, parse_findings = step.parse({**step.defaults_for(project.task.type), **raw})
            ctx.configs[step.id] = cfg
        # Asked before the checks: reading that ends while they run then still makes the page ask again, so
        # findings left out while the files were being read are never kept.
        reading = step.reading(cfg, ctx)
        ev = StepEvaluation(
            step_id=step.id,
            values=cfg.model_dump(),
            saved=saved,
            findings=parse_findings + step.check(cfg, ctx),
            recommendations=step.recommendations_that_differ(cfg, ctx),
            metrics=step.derive(cfg, ctx),
            defaults=step.default_config(project.task.type).model_dump(),  # type: ignore[union-attr]
            options=step.options(cfg, ctx),
            disabled=step.disabled(cfg, ctx),
            hidden=step.hidden(cfg, ctx),
            guide=step.guide(cfg, ctx),
        )
        if step.runnable:
            ev.run = run_state(store, jobs, ctx, step, cfg)
            if ev.run.status != "none":
                ev.report = step.report(cfg, store.artifacts_dir(project.id, step.id), ctx)
        ev.substeps = step.substep_states(cfg, ctx, ev.findings)
        if reading is not None:
            ev.reading = Reading(message=reading.message, progress=reading.progress)
        if lock is not None:
            ev.locked = {f: lock.reason(project) for f in model_lock.LOCKED.get(step.id, ())}
            ev.run_locked = tokenizer_fixed(project, step.id, lock)
        return ev

    def tokenizer_fixed(project: Project, sid: str, lock: model_lock.Lock | None) -> str | None:
        """Why the step may not run again: the trained tokenizer is part of the locked model."""
        built = store.artifacts_root(project.id) / sid / "meta.json"
        if lock is None or sid != model_lock.TOKENIZER or not built.is_file():
            return None
        return ("The tokenizer is part of the model since the project's first training: trained again, other "
                "data would give other tokens. For another tokenizer, change one of its settings: that starts a "
                "new project.")

    def refuse_locked(project: Project, step: Step, cfg: StepConfig) -> None:
        """A save that would change the model of a project that trained already: it goes to a new project."""
        lock = model_lock.find(store, project)
        changed = model_lock.changed(lock, step.id, cfg.model_dump(mode="json"))
        if changed:
            fields = step.Config.model_fields if step.Config else {}
            names = ", ".join((fields[f].title if f in fields and fields[f].title else f) for f in changed)
            raise HTTPException(409, f"{names}: fixed since the project's first training. Changing the model "
                                "starts a new project.")

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/api/steps")
    def list_steps() -> list[StepInfo]:
        return [
            StepInfo(
                id=s.id, title=s.title, summary=s.summary, milestone=s.milestone,
                implemented=s.implemented, tasks=list(s.tasks) if s.tasks else None,
                kinds=list(s.kinds) if s.kinds else None,
                runnable=s.runnable, run_label=s.run_label, rerun_label=s.rerun_label, summary_page=s.summary_page,
                monitored=s.monitored,
                cancel_label=s.cancel_label, stale_hint=s.stale_hint, stale_warns=s.stale_warns,
                config_schema=s.Config.model_json_schema() if s.Config else None,
            )
            for s in STEPS
        ]

    @app.get("/api/tasks")
    def list_tasks() -> list[TaskInfo]:
        return list(TASKS.values())

    def described(p: Project) -> Project:
        """Fill in what is read from the project's outputs: the base it took over, whether it has a model."""
        artifacts = store.artifacts_root(p.id)
        info = artifacts / "base" / "base.json"
        if p.kind == "finetune" and info.is_file():
            p.based_on = json.loads(info.read_text()).get("name")
        p.trained = trained_model(artifacts) is not None
        return p

    @app.get("/api/projects")
    def list_projects() -> list[Project]:
        return [described(p) for p in store.list()]

    @app.post("/api/projects", status_code=201)
    def create_project(body: CreateProject) -> Project:
        """A run on its own: it becomes the first run of a new project (prefer POST /api/umbrellas/{id}/runs)."""
        if body.umbrella is not None:
            get_umbrella(body.umbrella)
            phase: Phase = "pretraining" if body.kind == "scratch" else body.phase or "sft"
            if (phase == "pretraining") != (body.kind == "scratch"):
                raise HTTPException(422, "Only a run that builds its model from scratch is pre-training.")
            return store.create(body.name, Task(type=body.task), umbrella=body.umbrella, phase=phase)
        project = store.create(body.name, Task(type=body.task), body.kind)
        group_runs(store)
        return store.get(project.id)

    @app.post("/api/projects/{pid}/finetune", status_code=201)
    def finetune_project(pid: str, body: FineTuneFrom | None = None) -> Project:
        """A new fine-tune project that starts from this project's trained model, or one of its saved versions
        (chosen, taken over on its run)."""
        base = get_project(pid)
        vid = body.version if body else None
        if vid:
            entry = version_of(pid, vid)
            default_name, based_on = f"{base.name} v{entry['number']} fine-tuned", f"{base.name} v{entry['number']}"
        else:
            if trained_model(store.artifacts_root(pid)) is None:
                raise HTTPException(409, "This project has no trained model yet. Train it first.")
            default_name, based_on = f"{base.name} fine-tuned", base.name
        name = (body.name if body and body.name else default_name)[:100]
        phase: Phase = body.phase if body else "sft"
        if base.umbrella and (why := check_start(phase, base)):
            raise HTTPException(409, why)
        project = store.create(name, base.task, "finetune", based_on=based_on, umbrella=base.umbrella, phase=phase)
        chosen = BaseModelConfig(source="project", project=pid, version=version_value(pid, vid) if vid else "")
        store.save_step(project.id, "base", chosen.model_dump(mode="json"))
        return project

    # ---- projects (umbrellas) and their runs ------------------------------------------------------------

    @app.get("/api/umbrellas")
    def list_umbrellas() -> list[UmbrellaSummary]:
        group_runs(store)
        runs = store.list()
        out = []
        for u in store.umbrellas():
            mine = [r for r in runs if r.umbrella == u.id]
            counts = {ph: sum(r.phase == ph for r in mine) for ph in PHASE_NAMES}
            saved = {ph: sum(len(versions.listing(store.root / r.id)) for r in mine if r.phase == ph)
                     for ph in PHASE_NAMES}
            used = sum(storage.size(store.root / r.id) for r in mine)
            out.append(UmbrellaSummary(umbrella=u, runs=counts, checkpoints=saved, storage=used))
        return out

    @app.post("/api/umbrellas", status_code=201)
    def create_umbrella(body: CreateUmbrella) -> Umbrella:
        return store.create_umbrella(body.name, body.goal, body.description)

    @app.get("/api/umbrellas/{uid}")
    def umbrella_detail(uid: str) -> UmbrellaDetail:
        runs = graph(store, uid)
        for r in runs:  # each checkpoint with its model in one line
            for ck in r["checkpoints"]:
                ck["config"] = versions.config_of(store.root / r["id"], ck["id"])
        return UmbrellaDetail(umbrella=get_umbrella(uid), runs=runs)

    @app.patch("/api/umbrellas/{uid}")
    def change_umbrella(uid: str, body: UmbrellaChange) -> Umbrella:
        get_umbrella(uid)
        fields = {k: v.strip() for k, v in body.model_dump().items() if v is not None}
        return store.update_umbrella(uid, **fields)

    @app.delete("/api/umbrellas/{uid}", status_code=204)
    def delete_umbrella(uid: str) -> None:
        get_umbrella(uid)
        if any(jobs.busy(r.id) for r in store.runs(uid)):
            raise HTTPException(409, "A run of this project is still training. Stop it first.")
        store.delete_umbrella(uid)

    @app.post("/api/umbrellas/{uid}/runs", status_code=201)
    def create_run(uid: str, body: CreateRun) -> Project:
        """A new run in a project. Annealing and SFT start from a checkpoint of a run in the same project, or
        from the model of a run not trained yet (so a tree can be planned), taken over on the Base model step."""
        get_umbrella(uid)
        mine = store.runs(uid)
        name = body.name or f"{PHASE_NAMES[body.phase]} {sum(r.phase == body.phase for r in mine) + 1}"
        if body.phase == "pretraining":
            run = store.create(name, Task(), umbrella=uid, phase="pretraining")
            lock = model_lock.find(store, run)
            if lock is not None:  # the project's model: its settings and its trained tokenizer
                for sid in model_lock.LOCKED:
                    if (raw := store.load_step(lock.source.id, sid)) is not None:
                        store.save_step(run.id, sid, raw)
                tok = store.artifacts_root(lock.source.id) / model_lock.TOKENIZER
                if (tok / "meta.json").is_file():
                    shutil.copytree(tok, store.artifacts_root(run.id) / model_lock.TOKENIZER, dirs_exist_ok=True)
            return run
        if body.start is None:
            raise HTTPException(422, "Choose the checkpoint to start from.")
        base = get_project(body.start.run)
        if base.umbrella != uid:
            raise HTTPException(409, "A run starts from a checkpoint of the same project.")
        if why := check_start(body.phase, base):
            raise HTTPException(409, why)
        vid = body.start.version
        if vid:
            entry = version_of(base.id, vid)
            based_on = f"{base.name} v{entry['number']}"
        else:  # its current model: one trained already, or planned (the run is set up before its base trains)
            based_on = base.name
        run = store.create(name, base.task, based_on=based_on, umbrella=uid, phase=body.phase)
        chosen = BaseModelConfig(source="project", project=base.id, version=version_value(base.id, vid) if vid else "")
        store.save_step(run.id, "base", chosen.model_dump(mode="json"))
        return run

    @app.post("/api/projects/{pid}/fork", status_code=201)
    def fork_run(pid: str, body: ForkRun) -> Project:
        """A new project for a change to the model of a run whose project trained already: every setting of the
        run comes along with the change on top and the uploaded files are shared (hard links, so no space is
        used twice). Nothing is built yet: its steps run again."""
        run, step = get_project(pid), get_step(body.step)
        if run.kind != "scratch":
            raise HTTPException(409, "Only a run that builds its model from scratch starts a new project.")
        ctx = context(run)
        if step.id not in ctx.configs:
            raise HTTPException(404, f"Step '{step.id}' is not part of this run")
        changed, parse_findings = step.parse({**ctx.configs[step.id].model_dump(mode="json"), **body.values})
        if parse_findings:
            raise HTTPException(422, [f.model_dump() for f in parse_findings])
        old = store.umbrella(run.umbrella) if run.umbrella else None
        u = store.create_umbrella(body.name, old.goal if old else "", old.description if old else "")
        new = store.create(f"{PHASE_NAMES['pretraining']} 1", run.task, umbrella=u.id, phase="pretraining")
        for sid, cfg in ctx.configs.items():
            store.save_step(new.id, sid, (changed if sid == step.id else cfg).model_dump())
        src, dst = store.uploads_dir(run.id), store.uploads_dir(new.id)
        for f in src.rglob("*"):
            if f.is_file():
                target = dst / f.relative_to(src)
                target.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.link(f, target)
                except OSError:  # another disk, or links not allowed: a copy
                    shutil.copy2(f, target)
        return new

    # ---- saved versions of the trained model -----------------------------------------------------------

    def project_dir(pid: str) -> Path:
        get_project(pid)
        return store.artifacts_root(pid).parent

    def version_of(pid: str, vid: str) -> dict[str, Any]:
        try:
            return versions.read(project_dir(pid), vid)
        except versions.VersionNotFound:
            raise HTTPException(404, f"Version '{vid}' not found") from None

    def version_info(entry: dict[str, Any], run_dir: Path | None = None) -> VersionInfo:
        return VersionInfo(**{**entry, "label": versions.label(entry), "description": versions.describe(entry),
                              "lineage": entry.get("lineage") or [], "results": entry.get("results") or {},
                              "config": versions.config_of(run_dir, entry["id"]) if run_dir else None})

    @app.get("/api/projects/{pid}/versions")
    def list_versions(pid: str) -> list[VersionInfo]:
        return [version_info(e, project_dir(pid)) for e in versions.listing(project_dir(pid))]

    @app.get("/api/projects/{pid}/versions/{vid}/info")
    def version_details(pid: str, vid: str) -> dict[str, Any]:
        """What a checkpoint is, for its info page: the run, where in its training run it was saved, its model,
        settings and data, and the loss of the whole training run it belongs to with its step marked."""
        run, entry = get_project(pid), version_of(pid, vid)
        d = project_dir(pid)
        listed = versions.listing(d)
        entry = next((e for e in listed if e["id"] == vid), entry)
        ck = {**checkpoint(d, entry, start_of(d)), "config": versions.config_of(d, vid),
              "kept_step": entry.get("kept_step")}
        # The checkpoints of the same training run, oldest first; the newest holds the history of the whole run.
        same = sorted((e for e in listed if entry.get("run") and e.get("run") == entry.get("run")),
                      key=lambda e: e["number"]) or [entry]
        try:
            t = json.loads((d / versions.VERSIONS_DIR / same[-1]["id"] / "training.json").read_text())
        except (OSError, ValueError):
            t = {}
        h = t.get("history") or {}
        curve = {"points": h.get("points") or [], "evals": h.get("evals") or [], "uniform": t.get("uniform_loss"),
                 "steps": (t.get("train_config") or {}).get("steps") or entry.get("steps"),
                 "best_step": h.get("best_step") if h.get("restored_best") else None} if h else None
        return {
            "run": {"id": run.id, "name": run.name, "phase": run.phase},
            "checkpoint": ck,
            "settings": entry.get("settings") or {},
            "siblings": [{"id": e["id"], "number": e["number"], "step": e.get("step"), "kind": e.get("kind")}
                         for e in same],
            "curve": curve,
            "remote": t.get("remote"),
        }

    @app.get("/api/projects/{pid}/fit")
    def run_fit(pid: str) -> dict[str, Any]:
        """For the file explorer: whether each step's output matches the current settings, and each
        checkpoint's model in one line."""
        project = get_project(pid)
        ctx = context(project)
        outputs = {}
        for step in steps_for(project):
            if step.implemented and step.runnable and step.id in ctx.configs:
                st = run_state(store, jobs, ctx, step, ctx.configs[step.id])
                if st.status != "none":
                    outputs[step.id] = {"status": st.status, "reason": st.reason}
        d = project_dir(pid)
        return {"outputs": outputs, "checkpoints": {e["id"]: {"config": versions.config_of(d, e["id"])}
                                                    for e in versions.listing(d)}}

    @app.patch("/api/projects/{pid}/versions/{vid}")
    def rename_version(pid: str, vid: str, body: VersionName) -> VersionInfo:
        version_of(pid, vid)
        return version_info(versions.rename(project_dir(pid), vid, body.name))

    @app.delete("/api/projects/{pid}/versions/{vid}", status_code=204)
    def delete_version(pid: str, vid: str) -> None:
        version_of(pid, vid)
        if jobs.busy(pid):
            raise HTTPException(409, "This run is training. Stop it first, or delete the checkpoint afterwards.")
        versions.delete(project_dir(pid), vid)

    @app.post("/api/projects/{pid}/versions/{vid}/export")
    def export_version(pid: str, vid: str, body: package.ExportRequest) -> dict[str, Any]:
        """Pack a checkpoint with the code to run it, test the package on its own and save it as a zip in
        the Downloads folder."""
        version_of(pid, vid)
        try:
            return package.build(project_dir(pid), vid, body)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None

    @app.post("/api/reveal")
    def reveal(body: dict[str, str]) -> dict[str, bool]:
        """Show a saved package in the file manager."""
        try:
            package.reveal(Path(body.get("path", "")))
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        return {"ok": True}

    @app.post("/api/projects/{pid}/versions/{vid}/restore")
    def restore_version(pid: str, vid: str) -> VersionInfo:
        """Make a saved version the project's current model again, with the training settings it was trained
        with. The model it replaces stays saved as its own version."""
        version_of(pid, vid)
        if jobs.busy(pid):
            raise HTTPException(409, "A step of this project is still running. Stop it first.")
        versions.restore(project_dir(pid), vid)
        return version_info({**versions.read(project_dir(pid), vid), "current": True})

    @app.get("/api/projects/{pid}")
    def project_detail(pid: str) -> ProjectDetail:
        project = described(get_project(pid))
        statuses = []
        for step in steps_for(project):
            raw = store.load_step(pid, step.id)
            ev = evaluate(project, step, raw, saved=raw is not None)
            statuses.append(StepStatus(
                id=step.id, implemented=step.implemented, saved=ev.saved,
                errors=sum(f.level == "error" for f in ev.findings),
                warnings=sum(f.level == "warning" for f in ev.findings),
                run_status=ev.run.status if ev.run else None,
            ))
        umbrella = None
        if project.umbrella:
            with contextlib.suppress(UmbrellaNotFound):
                umbrella = store.umbrella(project.umbrella)
        return ProjectDetail(project=project, steps=statuses, umbrella=umbrella)

    @app.patch("/api/projects/{pid}")
    def change_run(pid: str, body: RunChange) -> Project:
        """Rename a run, or correct its phase (a run grouped from before has a guessed one)."""
        run = get_project(pid)
        fields: dict[str, Any] = {}
        if body.name is not None:
            fields["name"] = body.name.strip()
        if body.phase is not None and body.phase != run.phase:
            if (body.phase == "pretraining") != (run.kind == "scratch"):
                raise HTTPException(409, "Only a run that builds its model from scratch is pre-training.")
            fields["phase"] = body.phase
        return described(store.update(pid, **fields)) if fields else described(run)

    @app.delete("/api/projects/{pid}", status_code=204)
    def delete_project(pid: str) -> None:
        get_project(pid)
        if jobs.busy(pid):
            raise HTTPException(409, "A step of this project is still running. Stop it first.")
        store.delete(pid)

    @app.get("/api/projects/{pid}/files")
    def run_files(pid: str) -> list[dict[str, Any]]:
        """The files the run produced (artifacts/ and versions/), for the file explorer."""
        return inspector.list_files(project_dir(pid), [s for s in STEPS if s.summary_page])

    @app.get("/api/projects/{pid}/inspect")
    def inspect_file(pid: str, path: str, request: Request) -> dict[str, Any]:
        """What is inside one of those files (see core/inspector.py)."""
        try:
            return inspector.inspect(project_dir(pid), path, dict(request.query_params))
        except inspector.NotInspectable as e:
            raise HTTPException(404, str(e)) from None

    @app.post("/api/projects/{pid}/inspect/reveal")
    def reveal_file(pid: str, body: dict[str, str]) -> dict[str, bool]:
        """Show one of those files, or the folder of a step's results, in the file manager."""
        try:
            package.show_in_file_manager(inspector.resolve(project_dir(pid), body.get("path", ""), folders=True))
        except inspector.NotInspectable as e:
            raise HTTPException(404, str(e)) from None
        return {"ok": True}

    @app.get("/api/projects/{pid}/uploads")
    def list_uploads(pid: str) -> list[UploadedFile]:
        get_project(pid)
        return [UploadedFile(name=f.name, size=f.stat().st_size)
                for f in sorted(store.uploads_dir(pid).iterdir()) if f.is_file()]

    @app.post("/api/projects/{pid}/uploads", status_code=201)
    async def upload(pid: str, files: list[UploadFile] = File(...)) -> list[UploadedFile]:
        """Copy files into the project. Existing files with the same name are replaced."""
        get_project(pid)
        target_dir = store.uploads_dir(pid)
        saved = []
        for f in files:
            name = safe_filename(f.filename or "")
            dest = target_dir / name
            tmp = dest.with_name(f".{name}.part")
            with tmp.open("wb") as out:
                while chunk := await f.read(1 << 20):
                    out.write(chunk)
            tmp.replace(dest)
            saved.append(UploadedFile(name=name, size=dest.stat().st_size))
        return saved

    @app.delete("/api/projects/{pid}/uploads/{name}", status_code=204)
    def delete_upload(pid: str, name: str) -> None:
        get_project(pid)
        f = store.uploads_dir(pid) / safe_filename(name)
        if not f.is_file():
            raise HTTPException(404, "File not found")
        f.unlink()
        for ix in (f.parent / INDEX_DIR).glob(f"{f.name}.*.npz"):  # its index, if it was read
            ix.unlink(missing_ok=True)

    @app.get("/api/projects/{pid}/steps/{sid}")
    def get_step_state(pid: str, sid: str) -> StepEvaluation:
        project, step = get_project(pid), get_step(sid)
        raw = store.load_step(pid, sid)
        return evaluate(project, step, raw, saved=raw is not None)

    @app.post("/api/projects/{pid}/steps/{sid}/evaluate")
    def evaluate_draft(pid: str, sid: str, body: DraftValues) -> StepEvaluation:
        """Live feedback for form values; with ``save``, valid values are saved as well."""
        project, step = get_project(pid), get_step(sid)
        if body.save and step.implemented:
            cfg, parse_findings = step.parse({**step.defaults_for(project.task.type), **body.values})
            if not parse_findings:
                refuse_locked(project, step, cfg)
                store.save_step(pid, sid, cfg.model_dump())
                return evaluate(project, step, cfg.model_dump(), saved=True)
        return evaluate(project, step, body.values, saved=False)

    @app.put("/api/projects/{pid}/steps/{sid}")
    def save_step(pid: str, sid: str, body: StepValues) -> StepEvaluation:
        project, step = get_project(pid), get_step(sid)
        if not step.implemented:
            raise HTTPException(409, f"Step '{sid}' is not available yet ({step.milestone})")
        cfg, parse_findings = step.parse({**step.defaults_for(project.task.type), **body.values})
        if parse_findings:
            raise HTTPException(422, [f.model_dump() for f in parse_findings])
        refuse_locked(project, step, cfg)
        store.save_step(pid, sid, cfg.model_dump())
        return evaluate(project, step, cfg.model_dump(), saved=True)

    @app.post("/api/projects/{pid}/steps/{sid}/run", status_code=202)
    def run_step(pid: str, sid: str, body: StepValues) -> Job:
        """Save the given values and start the step's work in the background."""
        project, step = get_project(pid), get_step(sid)
        if not step.runnable or not step.applies(project):
            raise HTTPException(409, f"Step '{sid}' has nothing to run")
        cfg, parse_findings = step.parse({**step.defaults_for(project.task.type), **body.values})
        if parse_findings:
            raise HTTPException(422, [f.model_dump() for f in parse_findings])
        refuse_locked(project, step, cfg)
        if why := tokenizer_fixed(project, sid, model_lock.find(store, project)):
            raise HTTPException(409, why)
        ctx = context(project)
        ctx.configs[sid] = cfg
        errors = [f.message for f in step.check(cfg, ctx) if f.level == "error"]
        if errors:
            raise HTTPException(409, "Resolve these problems first: " + " ".join(errors))
        store.save_step(pid, sid, cfg.model_dump())
        try:
            return start_run(store, jobs, cache, ctx, step, cfg)
        except JobBusy as exc:
            raise HTTPException(409, str(exc)) from None

    @app.get("/api/jobs/{jid}")
    def get_job(jid: str) -> Job:
        job = jobs.get(jid)
        if job is None:
            raise HTTPException(404, "Job not found")
        return job

    @app.delete("/api/projects/{pid}/steps/{sid}/output")
    def discard_output(pid: str, sid: str) -> list[str]:
        """Remove what this step produced and everything built on it (the later steps' outputs), with its
        checkpoint. Settings stay. Returns the titles of the steps whose output was removed."""
        project, step = get_project(pid), get_step(sid)
        if jobs.busy(pid):
            raise HTTPException(409, "A step of this project is still running. Stop it first.")
        order = [s.id for s in steps_for(project)]
        if sid not in order:
            raise HTTPException(404, f"Step '{sid}' is not part of this project")
        root = store.artifacts_root(pid)
        lock = model_lock.find(store, project)
        if why := tokenizer_fixed(project, sid, lock):
            raise HTTPException(409, why)
        removed = []
        for s in steps_for(project)[order.index(sid):]:
            if tokenizer_fixed(project, s.id, lock):
                continue  # fixed with the model: it stays
            d = root / s.id
            if d.is_dir():
                if (d / "meta.json").is_file():
                    removed.append(s.title)
                shutil.rmtree(d)
        shutil.rmtree(root / CHECKPOINTS / step.id, ignore_errors=True)
        return removed

    @app.post("/api/jobs/{jid}/cancel")
    def cancel_job(jid: str) -> Job:
        if not jobs.cancel(jid):
            raise HTTPException(404, "Job not found")
        return jobs.get(jid)  # type: ignore[return-value]

    @app.get("/api/projects/{pid}/steps/{sid}/query/{name}")
    def query_step(pid: str, sid: str, name: str, request: Request) -> Any:
        get_project(pid)
        step = get_step(sid)
        out = store.artifacts_dir(pid, sid)
        if step.query_needs_output and not (out / "meta.json").is_file():
            raise HTTPException(404, "This step has not produced any output yet")
        try:
            return step.query(name, dict(request.query_params), out)
        except KeyError:
            raise HTTPException(404, f"Unknown query '{name}'") from None
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None

    # ---- the chat window ------------------------------------------------------------------------------

    @app.get("/api/python")
    def python_info() -> dict[str, Any]:
        """The python3 that code blocks run with."""
        return pyrun.info()

    @app.post("/api/python/run")
    def python_run(body: PythonCode, request: Request) -> StreamingResponse:
        """Run code in a fresh python3 process: its output as newline-separated JSON objects, as it is printed.
        When the window stops listening (closed, reloaded), the process is ended at once, even if it prints
        nothing."""
        try:
            items = pyrun.run(body.code)
            first = next(items)
        except OSError as exc:
            raise HTTPException(500, f"python3 could not be started: {exc}") from None

        async def watch() -> None:
            while not await request.is_disconnected():
                await asyncio.sleep(0.5)
            pyrun.stop(first["id"])

        async def lines() -> AsyncIterator[str]:
            watcher = asyncio.create_task(watch())
            try:
                yield json.dumps(first, ensure_ascii=False) + "\n"
                async for item in iterate_in_threadpool(items):
                    yield json.dumps(item, ensure_ascii=False) + "\n"
            finally:
                watcher.cancel()
                pyrun.stop(first["id"])

        return StreamingResponse(lines(), media_type="application/x-ndjson")

    @app.post("/api/python/stop/{run_id}")
    def python_stop(run_id: str) -> dict[str, bool]:
        """End a running code block's process."""
        return {"stopped": pyrun.stop(run_id)}


    # ---- the training monitor ---------------------------------------------------------------------------

    def training_status(run: Project) -> tuple[str, Any]:
        """running, stopped (can continue), done or none; with the latest training job."""
        job = jobs.latest(run.id, "training")
        d = store.root / run.id
        if job is not None and job.status == "running":
            return "running", job
        if training_step.resumable(d) is not None:
            return "stopped", job
        if (d / "artifacts" / "training" / "training.json").is_file():
            return "done", job
        return "none", job

    @app.get("/api/monitor")
    def monitor_runs() -> list[dict[str, Any]]:
        """Every run that trains or has trained, with its project, running ones first, then the newest."""
        out = []
        for u in store.umbrellas():
            for run in store.runs(u.id):
                status, job = training_status(run)
                if status == "none":
                    continue
                f = store.root / run.id / "artifacts" / "training" / "training.json"
                when = job.started_at.isoformat() if job else (
                    datetime.fromtimestamp(f.stat().st_mtime, UTC).isoformat() if f.is_file() else None)
                out.append({"run": run.id, "run_name": run.name, "project": u.id, "project_name": u.name,
                            "phase": run.phase, "status": status, "when": when})
        newest = lambda r: datetime.fromisoformat(r["when"]).timestamp() if r["when"] else 0.0  # noqa: E731
        return sorted(out, key=lambda r: (r["status"] != "running", -newest(r)))

    @app.get("/api/monitor/{pid}")
    def monitor_run(pid: str) -> dict[str, Any]:
        """What the Training Monitor shows of a run: its history (live while it trains), the computer's state
        now, its checkpoints and where a stopped run would continue."""
        run = get_project(pid)
        d = project_dir(pid)
        status, job = training_status(run)
        data = training_step.monitor_state(d, job.live if job and status == "running" else None)
        # a run on a cloud GPU: the readings of that machine are in its history; here only this computer's
        device = "cpu" if (data or {}).get("remote") else (data or {}).get("device", "cpu")
        return {
            "run": run.id, "run_name": run.name, "phase": run.phase, "status": status,
            "project": run.umbrella,
            "job": {"id": job.id, "status": job.status, "progress": job.progress, "message": job.message,
                    "started_at": job.started_at.isoformat(), "error": job.error} if job else None,
            "data": data,
            "system": telemetry.snapshot(device),
            "resume": training_step.resumable(d),
            "remote": remote_view(pid),
            "checkpoints": [{"id": e["id"], "number": e["number"], "label": versions.label(e), "kind": e.get("kind"),
                             "step": e.get("step"), "valid_loss": e.get("valid_loss"), "created_at": e["created_at"],
                             "current": bool(e.get("current")),
                             "size": storage.size(versions.version_dir(d, e["id"]))}
                            for e in versions.listing(d)],
        }

    def remote_view(pid: str) -> dict[str, Any] | None:
        """The run's cloud machine while it exists: GPU, price, cost so far."""
        note = rsession.read_note(plugin_routes.note_dir(store, pid))
        if note is None:
            return None
        return {k: note.get(k) for k in ("pod", "gpu_name", "price_per_hour", "datacenter", "started", "stop_at",
                                         "terminated")} | {"cost_so_far": rsession.cost_so_far(note)}

    plugin_routes.add_routes(app, store, jobs, context, get_project)

    def start_training(run: Project) -> Job:
        ctx = context(run)
        step = STEPS_BY_ID[training_step.TrainingStep.id]
        return start_run(store, jobs, cache, ctx, step, ctx.configs[step.id])

    plugin_routes.reattach(store, jobs, start_training)

    @app.get("/api/chat/checkpoints")
    def chat_checkpoints() -> list[dict[str, Any]]:
        """Every saved checkpoint of every project, to chat with."""
        return chat.checkpoints(store)

    @app.post("/api/chat")
    def chat_reply(req: chat.ChatRequest) -> StreamingResponse:
        """The model's answer to the last message: newline-separated JSON objects, sent as they are written."""
        get_project(req.run)
        try:
            items = chat.reply(store, req)
            first = next(items, None)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None

        def lines() -> Iterator[str]:
            if first is not None:
                yield json.dumps(first, ensure_ascii=False) + "\n"
                yield from (json.dumps(item, ensure_ascii=False) + "\n" for item in items)

        return StreamingResponse(lines(), media_type="application/x-ndjson")

    @app.get("/api/projects/{pid}/steps/{sid}/stream/{name}")
    def stream_step(pid: str, sid: str, name: str, request: Request) -> StreamingResponse:
        """Newline-separated JSON objects, sent as they are produced (e.g. tokens as the model writes them)."""
        get_project(pid)
        step = get_step(sid)
        root = store.artifacts_dir(pid, sid).parent
        try:
            items = step.stream(name, dict(request.query_params), root)
            first = next(items, None)
        except KeyError:
            raise HTTPException(404, f"Unknown stream '{name}'") from None
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None

        def lines() -> Iterator[str]:
            if first is None:
                return
            yield json.dumps(first, ensure_ascii=False) + "\n"
            try:
                for item in items:
                    yield json.dumps(item, ensure_ascii=False) + "\n"
            except ValueError as exc:
                yield json.dumps({"error": str(exc)}) + "\n"

        return StreamingResponse(lines(), media_type="application/x-ndjson")

    @app.post("/api/projects/{pid}/steps/{sid}/action/{name}")
    def step_action(pid: str, sid: str, name: str, body: dict[str, Any] | None = None) -> Any:
        get_project(pid)
        step = get_step(sid)
        out = store.artifacts_dir(pid, sid)
        if not (out / "meta.json").is_file():
            raise HTTPException(404, "This step has not produced any output yet")
        try:
            return step.action(name, body or {}, out)
        except KeyError:
            raise HTTPException(404, f"Unknown action '{name}'") from None
        except (ValueError, OSError) as exc:
            raise HTTPException(400, str(exc)) from None

    @app.get("/api/projects/{pid}/steps/{sid}/files/{name}")
    def step_file(pid: str, sid: str, name: str) -> FileResponse:
        get_project(pid)
        step = get_step(sid)
        out = store.artifacts_dir(pid, sid)
        if not (out / "meta.json").is_file() or name not in step.downloads(out):
            raise HTTPException(404, "No such file")
        return FileResponse(out / name, filename=name)

    if frontend_dist and (frontend_dist / "index.html").is_file():
        app.mount("/assets", StaticFiles(directory=frontend_dist / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str) -> FileResponse:
            f = (frontend_dist / path).resolve()
            if path and f.is_file() and f.is_relative_to(frontend_dist.resolve()):
                return FileResponse(f)
            return FileResponse(frontend_dist / "index.html")

    return app
