"""Running steps as background jobs and tracking whether their outputs are up to date.

A step's output lives in ``artifacts/<step-id>/`` together with ``meta.json``, which records the
config it was produced with and the outputs of earlier steps it used. When either changes, the
output is *stale*: still viewable, but it no longer matches the current settings.
"""

from __future__ import annotations

import json
import shutil
import time
import traceback
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from heimgeist.core.jobs import Job, JobManager
from heimgeist.core.progress import Progress
from heimgeist.core.project import Project, ProjectStore
from heimgeist.steps import STEPS, model_lock
from heimgeist.steps.base import RunContext, Step, StepConfig, StepContext

META = "meta.json"


class RunState(BaseModel):
    status: Literal["none", "fresh", "stale"]
    reason: str | None = None
    finished_at: datetime | None = None
    duration_s: float | None = None
    job: Job | None = None  # running, or the last one if it failed/was cancelled


def _read_meta(out_dir: Path) -> dict[str, Any] | None:
    f = out_dir / META
    return json.loads(f.read_text()) if f.is_file() else None


def _upstream(step: Step, project: Project) -> list[Step]:
    idx = next(i for i, s in enumerate(STEPS) if s.id == step.id)
    return [s for s in STEPS[:idx] if s.runnable and s.applies(project)]


def _upstream_stamps(store: ProjectStore, project_id: str, step: Step) -> dict[str, str | None]:
    stamps: dict[str, str | None] = {}
    for up in _upstream(step, store.get(project_id)):
        meta = _read_meta(store.artifacts_dir(project_id, up.id))
        stamps[up.id] = meta["finished_at"] if meta else None
    return stamps


def run_state(store: ProjectStore, jobs: JobManager, ctx: StepContext, step: Step, cfg: StepConfig) -> RunState:
    project_id = ctx.project.id
    job = jobs.active(project_id, step.id)
    if job is None:
        last = jobs.latest(project_id, step.id)
        job = last if last and last.status in ("failed", "cancelled") else None
    meta = _read_meta(store.artifacts_dir(project_id, step.id))
    if meta is None:
        return RunState(status="none", job=job)
    state = RunState(status="fresh", finished_at=meta["finished_at"], duration_s=meta.get("duration_s"), job=job)
    if meta["config"] != step.run_signature(cfg, ctx):
        state.status, state.reason = "stale", f"The settings changed since {step.stale_since}."
    elif ctx.model_locked and step.id == model_lock.TOKENIZER:
        pass  # fixed with the model: it no longer follows the data
    else:
        now = _upstream_stamps(store, project_id, step)
        changed = [s.title for s in _upstream(step, ctx.project) if now.get(s.id) != meta.get("inputs", {}).get(s.id)]
        if changed:
            state.status, state.reason = "stale", f"{', '.join(changed)} changed since {step.stale_since}."
    return state


def start_run(store: ProjectStore, jobs: JobManager, cache_dir: Path, ctx: StepContext, step: Step,
              cfg: StepConfig, then: Callable[[], None] | None = None) -> Job:
    """Run the step in the background; ``then`` is called after it finished well (e.g. to score the new model)."""
    project_id = ctx.project.id
    final = store.artifacts_dir(project_id, step.id)
    inputs = _upstream_stamps(store, project_id, step)
    signature = step.run_signature(cfg, ctx)

    def work(progress: Progress) -> None:
        started = time.monotonic()
        tmp = final.with_name(f".{step.id}.tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        try:
            step.run(cfg, RunContext(ctx=ctx, out_dir=tmp, cache_dir=cache_dir, progress=progress))
            (tmp / META).write_text(json.dumps({
                "config": signature,
                "inputs": inputs,
                "finished_at": datetime.now(UTC).isoformat(),
                "duration_s": round(time.monotonic() - started, 2),
            }, indent=2))
            # Swap in the new output only after it is complete.
            old = final.with_name(f".{step.id}.old")
            shutil.rmtree(old, ignore_errors=True)
            if final.exists():
                final.rename(old)
            tmp.rename(final)
            shutil.rmtree(old, ignore_errors=True)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        if then is not None:
            try:
                then()
            except Exception:  # what follows must not turn a finished run into a failed one
                traceback.print_exc()

    return jobs.start(project_id, step.id, work)
