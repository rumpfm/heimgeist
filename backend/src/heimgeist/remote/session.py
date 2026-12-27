"""The app's side of a remote run: put the bundle into storage, start a worker, follow it, stop it, bring the
results back.

A started run is noted in ``remote.json`` (in the run's checkpoint folder) as soon as its machine exists, so the
app can pick it up again after it was closed: the machine keeps training meanwhile. The note is removed once the
results are back and the machine is gone.

Storage layout, from the volume's root (``heimgeist/<run>/...``):

    files/      token files and other inputs, named after their content: a second run uploads nothing again
    jobs/<id>/  spec.json and out/ (the worker's results); deleted once the results are back
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import secrets as pysecrets
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import httpx

from heimgeist.remote import bundle
from heimgeist.remote.provider import GpuProvider, Pod, ProviderError, RunStorage, WorkerLaunch, WorkerStorage

REMOTE = "remote.json"
PORT = 8000
POLL_SECONDS = 3.0
STORAGE_POLL_SECONDS = 10.0  # the storage is read this often when the worker's port does not answer
POD_POLL_SECONDS = 30.0
STOP_WAIT_SECONDS = 15 * 60  # a worker asked to stop gets this long to save before its machine is ended
START_WAIT_SECONDS = 30 * 60  # a machine that has not started training by then is ended
READY_POLL_SECONDS = 5.0  # a direct run asks this often whether the machine answers yet
MOUNT_ROOT = "/workspace"

Report = Callable[[float | None, str, dict[str, Any] | None], None]  # fraction, message, history


@dataclass(frozen=True)
class Target:
    """Where and how to train."""

    gpu: str
    gpu_name: str
    price_per_hour: float
    max_hours: float
    image: str
    datacenter: str
    volume_id: str
    direct: bool = False  # no network volume: the files go to the machine's own disk through the worker
    disk_gb: int = 20  # the machine's own disk


@dataclass
class Outcome:
    status: str  # finished, stopped, diverged, failed, terminated
    error: str | None = None
    history: dict[str, Any] | None = None
    model: Path | None = None
    snapshots: list[tuple[int, Path, dict[str, Any]]] = field(default_factory=list)
    checkpoint: Path | None = None
    checkpoint_info: dict[str, Any] | None = None
    cost: float | None = None  # USD, estimated from the price and the time the machine ran


def fingerprint(path: Path) -> str:
    st = path.stat()
    return hashlib.sha256(f"{path.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()[:12]


def _size(n: float) -> str:
    return f"{n / 2**30:.2f} GB" if n >= 2**30 else f"{n / 2**20:.0f} MB"


def read_note(record_dir: Path) -> dict[str, Any] | None:
    try:
        return json.loads((record_dir / REMOTE).read_text())
    except (OSError, ValueError):
        return None


def _write_note(record_dir: Path, note: dict[str, Any]) -> None:
    record_dir.mkdir(parents=True, exist_ok=True)
    bundle.write_json(record_dir / REMOTE, note)


def cost_so_far(note: dict[str, Any], now: float | None = None) -> float | None:
    price, started = note.get("price_per_hour"), note.get("started")
    if price is None or started is None:
        return None
    end = note.get("ended") or now or time.time()
    return price * max(0.0, end - started) / 3600


def terminate(provider: GpuProvider, record_dir: Path) -> bool:
    """End the run's machine now. The run notices and brings back what was saved."""
    note = read_note(record_dir)
    if note is None:
        return False
    note["terminated"] = True
    _write_note(record_dir, note)
    provider.terminate(note["pod"])
    return True


def worker_storage(provider: GpuProvider, note: dict[str, Any]) -> WorkerStorage:
    """The disk of a run's machine, for a run without a network volume."""
    pod = Pod(id=note["pod"], name="", status="RUNNING", gpu=None, gpu_count=1, cost_per_hour=None,
              datacenter=None, created_at=None, started_at=None, stop_at=None)
    return WorkerStorage(provider.worker_url(pod, note["port"]), note["token"])


class Session:
    def __init__(self, provider: GpuProvider, storage: RunStorage | None, record_dir: Path, work_dir: Path,
                 report: Report, should_stop: Callable[[], bool], run_key: str) -> None:
        self.provider = provider
        self.storage: RunStorage = storage  # type: ignore[assignment]  # set at launch for a direct run
        self.record_dir, self.work_dir = record_dir, work_dir
        self.report, self.should_stop = report, should_stop
        self.base = f"heimgeist/{run_key}"

    # ---- upload --------------------------------------------------------------------------------------

    def _put(self, local: Path, key: str, what: str, fraction: float | None, where: str) -> None:
        def progress(done: int, total: int) -> None:
            self.report(fraction, f"Uploading {what} to {where}… {done / max(1, total):.0%} "
                        f"({_size(done)} of {_size(total)})", None)

        self.report(fraction, f"Checking {what} on {where}…", None)
        self.storage.put_if_changed(local, key, progress, self.should_stop)

    def keys_for(self, files: dict[str, Path | None]) -> dict[str, str | None]:
        """Where each input goes in storage: token files keep their names (they carry their encoding's
        fingerprint), other files get their content's."""
        out: dict[str, str | None] = {}
        for role, local in files.items():
            if local is None:
                out[role] = None
            elif role in ("train", "valid", "replay"):
                out[role] = f"{self.base}/files/{local.name}"
            else:
                out[role] = f"{self.base}/files/{local.stem}.{fingerprint(local)}{local.suffix}"
        return out

    def upload(self, files: dict[str, Path | None], where: str = "the network volume") -> dict[str, str | None]:
        """Put the run's inputs into storage; their paths there, for the spec."""
        names = {"train": "the training text", "valid": "the validation text", "replay": "the original text",
                 "start": "the starting weights", "tokenizer": "the tokenizer", "checkpoint": "the checkpoint"}
        keys = self.keys_for(files)
        for role, local in files.items():
            if self.should_stop():
                raise InterruptedError("Stopped before training started")
            if local is None:
                continue
            parts = bundle.token_files(local) if role in ("train", "valid", "replay") else [local]
            for part in parts:
                key = f"{self.base}/files/{part.name}" if part is not local or role in ("train", "valid", "replay") \
                    else keys[role]
                self._put(part, key, names[role], 0.0, where)  # type: ignore[arg-type]
        return keys

    # ---- start ----------------------------------------------------------------------------------------

    def launch(self, spec: dict[str, Any], target: Target, name: str) -> dict[str, Any]:
        """Start the machine. With a network volume the spec is put there first; a direct run sends it with the
        files once the machine answers (``send``)."""
        job = f"{spec['run_id']}-{pysecrets.token_hex(3)}"
        job_key = f"{self.base}/jobs/{job}"
        if not target.direct:
            self.storage.write_text(f"{job_key}/{bundle.SPEC}", json.dumps(spec))
        token = pysecrets.token_urlsafe(24)
        env = {"HEIMGEIST_ROOT": MOUNT_ROOT, "HEIMGEIST_BUNDLE": f"{job_key}/{bundle.SPEC}",
               "HEIMGEIST_OUT": f"{job_key}/out", "HEIMGEIST_TOKEN": token, "HEIMGEIST_PORT": str(PORT),
               "HEIMGEIST_MODE": "direct" if target.direct else "volume"}
        stop_at = (datetime.now(UTC) + timedelta(hours=target.max_hours)).replace(microsecond=0)
        self.report(0.0, f"Starting a machine with {target.gpu_name}…", None)
        pod = self.provider.launch(WorkerLaunch(
            name=name, image=target.image, gpu=target.gpu, env=env, port=PORT,
            stop_at=stop_at.isoformat().replace("+00:00", "Z"), disk_gb=target.disk_gb,
            datacenter="" if target.direct else target.datacenter, volume_id="" if target.direct else target.volume_id))
        note = {"pod": pod.id, "job": job_key, "out": f"{job_key}/out", "token": token, "port": PORT,
                "gpu": target.gpu, "gpu_name": target.gpu_name, "price_per_hour": pod.cost_per_hour or
                target.price_per_hour, "datacenter": pod.datacenter or target.datacenter, "started": time.time(),
                "stop_at": stop_at.isoformat(), "image": target.image, "steps": spec["train_config"]["steps"],
                "mode": "direct" if target.direct else "volume", "sent": not target.direct}
        _write_note(self.record_dir, note)
        if target.direct:
            self.storage = worker_storage(self.provider, note)
        return note

    def send(self, note: dict[str, Any], spec: dict[str, Any], files: dict[str, Path | None]) -> None:
        """A direct run: wait until the machine answers, copy the files to its disk, and let it start."""
        storage = self.storage
        assert isinstance(storage, WorkerStorage)
        while not storage.health():
            if self.should_stop():
                raise InterruptedError("Stopped before training started")
            pod = self.provider.pod(note["pod"])
            if pod is None or pod.gone:
                raise ProviderError(f"The machine ended ({pod.status if pod else 'deleted'}) before it started.")
            if time.time() - note["started"] > START_WAIT_SECONDS:
                raise ProviderError(f"The machine did not start within {START_WAIT_SECONDS // 60} minutes.")
            cost = cost_so_far(note)
            self.report(0.0, f"Waiting for the machine to start ({pod.status.lower()})… "
                        + (f"${cost:.2f} so far" if cost is not None else ""), None)
            time.sleep(READY_POLL_SECONDS)
        self.upload(files, where="the machine")
        storage.write_text(f"{note['job']}/{bundle.SPEC}", json.dumps(spec))
        storage.start()
        note = {**(read_note(self.record_dir) or note), "sent": True}
        _write_note(self.record_dir, note)

    # ---- follow ---------------------------------------------------------------------------------------

    def _http_status(self, note: dict[str, Any], pod: Pod | None) -> dict[str, Any] | None:
        if pod is None:
            return None
        try:
            r = httpx.get(self.provider.worker_url(pod, note["port"]) + "/status", timeout=10.0,
                          headers={"Authorization": f"Bearer {note['token']}"})
            return r.json() if r.status_code == 200 else None
        except (httpx.HTTPError, ValueError):
            return None

    def _stored_json(self, key: str) -> dict[str, Any] | None:
        try:
            text = self.storage.read_text(key)
            return json.loads(text) if text else None
        except (ProviderError, ValueError):
            return None

    def _ask_to_stop(self, note: dict[str, Any], pod: Pod | None) -> None:
        if pod is not None:
            with contextlib.suppress(httpx.HTTPError):
                httpx.post(self.provider.worker_url(pod, note["port"]) + "/stop", timeout=10.0,
                           headers={"Authorization": f"Bearer {note['token']}"})
        with contextlib.suppress(ProviderError):
            self.storage.write_text(f"{note['out']}/{bundle.STOP}", "stop")  # the worker also looks there

    def follow(self, note: dict[str, Any], steps: int) -> Outcome:
        pod: Pod | None = None
        pod_state = "unknown"  # alive, gone, or unknown while the provider cannot be asked
        last_pod = last_storage = 0.0
        stop_sent_at: float | None = None
        history: dict[str, Any] | None = None
        done: dict[str, Any] | None = None
        gone_reason = ""
        while True:
            now = time.monotonic()
            if now - last_pod >= POD_POLL_SECONDS or pod_state == "unknown":
                last_pod = now
                try:
                    pod = self.provider.pod(note["pod"])
                    pod_state = "gone" if pod is None or pod.gone else "alive"
                except ProviderError:
                    pass  # the provider cannot be reached right now: try again later
                if pod is not None and pod.cost_per_hour and pod.cost_per_hour != note.get("price_per_hour"):
                    note = {**(read_note(self.record_dir) or note), "price_per_hour": pod.cost_per_hour}
                    _write_note(self.record_dir, note)
            if self.should_stop() and stop_sent_at is None:
                stop_sent_at = now
                self.report(None, "Asking the worker to stop and save…", history)
                self._ask_to_stop(note, pod)
            status = self._http_status(note, pod if pod and pod.status == "RUNNING" else None)
            if status is None and now - last_storage >= STORAGE_POLL_SECONDS:
                last_storage = now
                status = self._stored_json(f"{note['out']}/{bundle.STATUS}")
                stored_done = self._stored_json(f"{note['out']}/{bundle.DONE}")
                if stored_done:
                    status = {**(status or {}), "done": stored_done}
            if status:
                history = status.get("history") or history
                h = history or {}
                fraction = (h.get("steps_done") or 0) / steps if steps else None
                cost = cost_so_far(note)
                where = f" · {note.get('gpu_name')}" + (f" · ${cost:.2f} so far" if cost is not None else "")
                self.report(fraction, (status.get("message") or "Training…") + where, history)
                done = status.get("done") or done
            if done:
                break
            if pod_state == "gone":
                # gone without saying how it ended: read the storage once more before giving up
                done = self._stored_json(f"{note['out']}/{bundle.DONE}")
                if done:
                    break
                fresh = read_note(self.record_dir) or note  # "Terminate now" marks the note from another thread
                gone_reason = "terminated" if fresh.get("terminated") else (
                    f"The machine ended ({pod.status if pod else 'deleted'}) before training finished.")
                break
            if stop_sent_at is not None and now - stop_sent_at > STOP_WAIT_SECONDS:
                gone_reason = "The worker did not stop in time, so its machine was ended."
                break
            if history is None and time.time() - note["started"] > START_WAIT_SECONDS:
                gone_reason = ("The machine did not start training within "
                               f"{START_WAIT_SECONDS // 60} minutes, so it was ended.")
                break
            time.sleep(POLL_SECONDS)
        return self._collect(note, done, history, gone_reason)

    # ---- bring back -----------------------------------------------------------------------------------

    def _get(self, key: str, local: Path, what: str) -> Path | None:
        if self.storage.stat(key) is None:
            return None

        def progress(done: int, total: int) -> None:
            self.report(None, f"Downloading {what}… {done / max(1, total):.0%} ({_size(done)} of {_size(total)})",
                        None)

        self.storage.download(key, local, progress)
        return local

    def _collect(self, note: dict[str, Any], done: dict[str, Any] | None, history: dict[str, Any] | None,
                 gone_reason: str) -> Outcome:
        out_key, local = note["out"], self.work_dir
        local.mkdir(parents=True, exist_ok=True)
        direct = note.get("mode") == "direct"
        if done:
            status, error = done.get("status", "failed"), done.get("error")
        elif gone_reason == "terminated":
            status, error = "terminated", None
        else:
            status, error = "failed", gone_reason
        if not direct:  # the results are on the volume: billing for the machine ends now
            self._end(note)
        outcome = Outcome(status=status, error=error)
        try:
            self._fetch(outcome, out_key, local, history)
        except ProviderError:
            if not direct:
                raise
            # a direct run whose machine is gone took its results with it
            outcome.error = outcome.error or "The machine ended before its results could be fetched."
        if direct:  # its results lived on the machine's disk: end it only now that they are here
            with contextlib.suppress(ProviderError):
                cast(WorkerStorage, self.storage).finish()
            self._end(note)
        outcome.cost = cost_so_far(read_note(self.record_dir) or note)
        return outcome

    def _end(self, note: dict[str, Any]) -> None:
        with contextlib.suppress(ProviderError):
            self.provider.terminate(note["pod"])
        _write_note(self.record_dir, {**(read_note(self.record_dir) or note), "ended": time.time()})

    def _fetch(self, outcome: Outcome, out_key: str, local: Path, history: dict[str, Any] | None) -> None:
        stored = self._stored_json(f"{out_key}/{bundle.HISTORY}") or \
            (self._stored_json(f"{out_key}/{bundle.STATUS}") or {}).get("history")
        outcome.history = stored or history
        if outcome.status in ("finished", "stopped"):
            outcome.model = self._get(f"{out_key}/{bundle.MODEL}", local / bundle.MODEL, "the model")
        for f in sorted(self.storage.list(f"{out_key}/{bundle.SNAPSHOTS}/"), key=lambda f: f.key):
            if f.key.endswith(".pt"):
                step = int(Path(f.key).stem)
                hist = self._stored_json(f.key[:-3] + ".json") or {}
                path = self._get(f.key, local / bundle.SNAPSHOTS / f"{step}.pt", f"the model after step {step:,}")
                if path is not None:
                    outcome.snapshots.append((step, path, hist))
        if outcome.status != "finished":  # a run that did not finish can continue from its last checkpoint
            outcome.checkpoint_info = self._stored_json(f"{out_key}/{bundle.CHECKPOINT_INFO}")
            if outcome.checkpoint_info:
                outcome.checkpoint = self._get(f"{out_key}/{bundle.CHECKPOINT}", local / bundle.CHECKPOINT,
                                               "the checkpoint")

    def clean_up(self, note: dict[str, Any]) -> None:
        """Remove the job's files from storage (the inputs stay for the next run) and the note. A direct run's
        files went with its machine."""
        if note.get("mode") == "direct":
            (self.record_dir / REMOTE).unlink(missing_ok=True)
            return
        try:
            for f in self.storage.list(note["job"] + "/"):
                self.storage.delete(f.key)
        except ProviderError:
            pass
        (self.record_dir / REMOTE).unlink(missing_ok=True)
