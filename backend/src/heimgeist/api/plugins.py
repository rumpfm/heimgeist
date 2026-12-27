"""Routes of the Plug-ins section: Configure RunPod (keys, volume, test), the account, machines and files, and
ending a run's cloud machine. Mounted by api/app.py."""

from __future__ import annotations

import shutil
import tempfile
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile

from heimgeist.core.jobs import Job, JobBusy, JobManager
from heimgeist.core.progress import Progress
from heimgeist.core.project import Project, ProjectStore
from heimgeist.remote import plugins
from heimgeist.remote import session as rsession
from heimgeist.remote.provider import ProviderError
from heimgeist.remote.runpod import BILLING_URL, CONSOLE_URL
from heimgeist.steps import STEPS_BY_ID
from heimgeist.steps.base import StepContext, StepNotReady
from heimgeist.steps.training import REMOTE_DIR, TrainingStep
from heimgeist.steps.training_remote import forget_catalog

JOBS = "plugin:runpod"  # the job manager's project id for transfers
UPLOADS = "uploads"  # files pushed by hand go here on the volume


def note_dir(store: ProjectStore, pid: str) -> Path:
    return store.artifacts_root(pid) / REMOTE_DIR / TrainingStep.id


def _fail(exc: Exception) -> HTTPException:
    return HTTPException(502 if isinstance(exc, ProviderError) else 400, str(exc))


def add_routes(app: FastAPI, store: ProjectStore, jobs: JobManager, context: Callable[[Project], StepContext],
               get_project: Callable[[str], Project]) -> None:

    def runs() -> list[Project]:
        return [r for u in store.umbrellas() for r in store.runs(u.id)]

    def notes() -> dict[str, tuple[Project, dict[str, Any]]]:
        """Pod id → the run whose machine it is, with its note."""
        out = {}
        for r in runs():
            note = rsession.read_note(note_dir(store, r.id))
            if note and note.get("pod"):
                out[note["pod"]] = (r, note)
        return out

    def call(fn: Callable[[], Any]) -> Any:
        try:
            return fn()
        except (ProviderError, ValueError) as exc:
            raise _fail(exc) from None

    # ---- settings ----------------------------------------------------------------------------------------

    @app.get("/api/plugins")
    def plugin_list() -> list[dict[str, Any]]:
        return plugins.summary()

    @app.get("/api/plugins/runpod")
    def runpod_settings() -> dict[str, Any]:
        return plugins.view()

    @app.put("/api/plugins/runpod")
    def change_runpod(body: plugins.RunPodChange) -> dict[str, Any]:
        call(lambda: plugins.change(body))
        forget_catalog()
        return plugins.view()

    @app.post("/api/plugins/runpod/test")
    def test_runpod() -> dict[str, Any]:
        forget_catalog()
        return {"result": plugins.test(), "settings": plugins.view()}

    @app.post("/api/plugins/runpod/open/{page}")
    def open_runpod_page(page: str) -> dict[str, bool]:
        """Open RunPod's billing page or console in the system's browser (the window cannot show them)."""
        url = {"billing": BILLING_URL, "console": CONSOLE_URL}.get(page)
        if url is None:
            raise HTTPException(404, "Unknown page")
        import webbrowser

        return {"opened": webbrowser.open(url)}

    @app.get("/api/plugins/runpod/images")
    def runpod_images() -> dict[str, Any]:
        return plugins.worker_images()

    @app.get("/api/plugins/runpod/volumes")
    def runpod_volumes() -> list[dict[str, Any]]:
        return call(lambda: plugins.provider().volumes())

    # ---- account, machines -------------------------------------------------------------------------------

    @app.get("/api/plugins/runpod/account")
    def runpod_account() -> dict[str, Any]:
        def load() -> dict[str, Any]:
            p = plugins.provider()
            acc = p.account()
            s = plugins.load()
            volume = None
            if s.volume_id:
                v = next((x for x in p.volumes() if x.get("id") == s.volume_id), None)
                if v is not None:
                    price = p.volume_price(v.get("dataCenter") or s.datacenter, v.get("type") or "STANDARD")
                    volume = {"id": v["id"], "name": v.get("name"), "size_gb": v.get("size"), "type": v.get("type"),
                              "datacenter": v.get("dataCenter"), "price_per_gb_month": price,
                              "per_month": price * v["size"] if price is not None and v.get("size") else None}
            return {"balance": acc.balance, "spend_per_hour": acc.spend_per_hour,
                    "balance_source": acc.balance_source, "billing_url": BILLING_URL, "console_url": CONSOLE_URL,
                    "volume": volume}
        return call(load)

    @app.get("/api/plugins/runpod/pods")
    def runpod_pods() -> list[dict[str, Any]]:
        mine = notes()
        out = []
        for pod in call(lambda: plugins.provider().pods()):
            item = pod.to_json()
            if pod.id in mine:
                run, note = mine[pod.id]
                item.update(run=run.id, run_name=run.name, ours=True, cost_so_far=rsession.cost_so_far(note))
            out.append(item)
        return out

    @app.delete("/api/plugins/runpod/pods/{pod_id}", status_code=204)
    def terminate_pod(pod_id: str) -> None:
        mine = notes()
        p = call(plugins.provider)
        if pod_id in mine:  # the run notices, brings back its checkpoint and ends
            call(lambda: rsession.terminate(p, note_dir(store, mine[pod_id][0].id)))
        else:
            call(lambda: p.terminate(pod_id))

    @app.post("/api/monitor/{pid}/terminate")
    def terminate_run(pid: str) -> dict[str, bool]:
        """End the run's cloud machine now, without waiting for the worker to save."""
        get_project(pid)
        p = call(plugins.provider)
        if not call(lambda: rsession.terminate(p, note_dir(store, pid))):
            raise HTTPException(404, "This run has no cloud machine.")
        return {"terminated": True}

    # ---- files on the network volume ---------------------------------------------------------------------

    @app.get("/api/plugins/runpod/files")
    def volume_files() -> dict[str, Any]:
        names = {r.id: r.name for r in runs()}
        files = call(lambda: plugins.storage().list(""))
        out = []
        for f in files:
            parts = f.key.split("/")
            run = parts[1] if len(parts) > 2 and parts[0] == "heimgeist" else None
            out.append({"key": f.key, "size": f.size, "modified": f.modified, "run": run,
                        "run_name": names.get(run) if run else None,
                        "kind": "input" if run and len(parts) > 2 and parts[2] == "files" else
                        "job" if run else "upload" if parts[0] == UPLOADS else "other"})
        return {"files": out, "bytes": sum(f.size for f in files)}

    @app.delete("/api/plugins/runpod/files", status_code=204)
    def delete_volume_file(key: str) -> None:
        call(lambda: plugins.storage().delete(key))

    def transfer(step_id: str, work: Callable[[Progress], None]) -> Job:
        try:
            return jobs.start(JOBS, step_id, work)
        except JobBusy as exc:
            raise HTTPException(409, str(exc)) from None

    @app.post("/api/plugins/runpod/files", status_code=202)
    def push_files(files: list[UploadFile] = File(...)) -> Job:
        """Copy files from this computer to the volume (under uploads/), in the background."""
        st = call(plugins.storage)
        tmp = Path(tempfile.mkdtemp(prefix="heimgeist-push-"))
        local = []
        for f in files:
            name = Path(f.filename or "file").name
            dest = tmp / name
            with dest.open("wb") as out:
                shutil.copyfileobj(f.file, out, 8 << 20)
            local.append(dest)

        def work(progress: Progress) -> None:
            try:
                for i, path in enumerate(local):
                    def step(done: int, total: int, i: int = i, name: str = path.name) -> None:
                        progress((i + done / max(1, total)) / len(local),
                                 f"Uploading {name}… {done / max(1, total):.0%}")
                    st.upload(path, f"{UPLOADS}/{path.name}", step)
            finally:
                shutil.rmtree(tmp, ignore_errors=True)

        return transfer(f"upload:{tmp.name}", work)

    @app.post("/api/plugins/runpod/push/{pid}", status_code=202)
    def push_run(pid: str) -> Job:
        """Copy a run's prepared data, starting weights and tokenizer to the volume ahead of training."""
        run = get_project(pid)
        st, p = call(plugins.storage), call(plugins.provider)
        step: TrainingStep = STEPS_BY_ID[TrainingStep.id]  # type: ignore[assignment]

        def work(progress: Progress) -> None:
            ctx = context(run)
            files = step.cloud_inputs(ctx, store.artifacts_root(pid), lambda f, m: progress(f, m))
            sess = rsession.Session(p, st, note_dir(store, pid), store.artifacts_root(pid) / ".push",
                                    lambda f, m, h: progress(f, m), lambda: False, run_key=pid)
            sess.upload(files)

        return transfer(f"push:{pid}", work)


def reattach(store: ProjectStore, jobs: JobManager, start: Callable[[Project], Any]) -> list[str]:
    """Follow again every run whose cloud machine was started before Heimgeist was last closed."""
    out = []
    for u in store.umbrellas():
        for run in store.runs(u.id):
            if not (note_dir(store, run.id) / rsession.REMOTE).is_file() or jobs.busy(run.id):
                continue
            try:
                start(run)
                out.append(run.id)
            except (StepNotReady, JobBusy, ProviderError, OSError, ValueError):
                traceback.print_exc()
    return out
