"""Background jobs: long-running step work (downloads, data preparation, later training).

Jobs run in worker threads, report progress, and can be cancelled. The GUI polls their state.
"""

from __future__ import annotations

import threading
import traceback
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel

from heimgeist.core.progress import Cancelled, Progress

JobStatus = Literal["running", "done", "failed", "cancelled"]


class Job(BaseModel):
    id: str
    project_id: str
    step_id: str
    status: JobStatus = "running"
    progress: float | None = None
    message: str = "Starting…"
    error: str | None = None
    live: list[dict[str, Any]] | None = None  # result panels while the job runs (e.g. a training curve)
    started_at: datetime
    finished_at: datetime | None = None


class JobBusy(RuntimeError):
    pass


class JobManager:
    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._cancel: dict[str, threading.Event] = {}
        self._lock = threading.Lock()

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.model_copy() if job else None

    def active(self, project_id: str, step_id: str) -> Job | None:
        with self._lock:
            for job in self._jobs.values():
                if job.project_id == project_id and job.step_id == step_id and job.status == "running":
                    return job.model_copy()
        return None

    def latest(self, project_id: str, step_id: str) -> Job | None:
        with self._lock:
            jobs = [j for j in self._jobs.values() if j.project_id == project_id and j.step_id == step_id]
            return max(jobs, key=lambda j: j.started_at).model_copy() if jobs else None

    def busy(self, project_id: str) -> bool:
        """Whether any step of the project is running."""
        with self._lock:
            return any(j.project_id == project_id and j.status == "running" for j in self._jobs.values())

    def start(self, project_id: str, step_id: str, work: Callable[[Progress], None]) -> Job:
        with self._lock:
            if any(j.project_id == project_id and j.step_id == step_id and j.status == "running"
                   for j in self._jobs.values()):
                raise JobBusy(f"Step '{step_id}' is already running")
            job = Job(id=uuid.uuid4().hex[:12], project_id=project_id, step_id=step_id,
                      started_at=datetime.now(UTC))
            self._jobs[job.id] = job
            cancel = self._cancel[job.id] = threading.Event()

        def progress(fraction: float | None, message: str, live: list[dict[str, Any]] | None = None) -> None:
            if cancel.is_set():
                raise Cancelled()
            with self._lock:
                job.progress = None if fraction is None else max(0.0, min(1.0, fraction))
                job.message = message
                if live is not None:
                    job.live = live

        def run() -> None:
            try:
                work(progress)
                status, error = "done", None
            except Cancelled:
                status, error = "cancelled", None
            except Exception as exc:  # reported to the user, not swallowed
                traceback.print_exc()
                status, error = "failed", str(exc) or exc.__class__.__name__
            with self._lock:
                job.status = status
                job.error = error
                job.finished_at = datetime.now(UTC)
                if status == "done":
                    job.progress, job.message = 1.0, "Finished"

        threading.Thread(target=run, name=f"job-{job.id}", daemon=True).start()
        return job.model_copy()

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            ev = self._cancel.get(job_id)
        if ev is None:
            return False
        ev.set()
        return True

    def wait(self, job_id: str, timeout: float = 60.0) -> Job | None:
        """Block until the job finished (used by tests)."""
        import time

        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            job = self.get(job_id)
            if job is None or job.status != "running":
                return job
            time.sleep(0.02)
        return self.get(job_id)
