"""What Heimgeist needs from a GPU provider and its storage. RunPod is the first provider (``runpod.py``);
others implement the same two classes.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

Progress = Callable[[int, int], None]  # bytes done, bytes in all


class ProviderError(RuntimeError):
    """The provider refused or could not be reached; the message is shown to the user."""


@dataclass(frozen=True)
class GpuType:
    id: str  # what the provider calls it when starting a worker
    name: str
    memory_gb: int
    price_per_hour: float  # USD, one GPU, on demand
    available: bool = True  # in the storage's datacenter, now


@dataclass
class Pod:
    """A rented machine."""

    id: str
    name: str
    status: str  # PROVISIONING, STARTING, RUNNING, EXITED, ERROR, TERMINATED (RunPod's words)
    gpu: str | None
    gpu_count: int
    cost_per_hour: float | None  # USD
    datacenter: str | None
    created_at: str | None
    started_at: str | None
    stop_at: str | None
    image: str | None = None
    ours: bool = False  # started by Heimgeist
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def gone(self) -> bool:
        return self.status in ("TERMINATED", "EXITED", "ERROR")

    def to_json(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if k != "raw"} | {"gone": self.gone}


@dataclass(frozen=True)
class WorkerLaunch:
    """What starting a worker needs."""

    name: str
    image: str
    gpu: str
    env: dict[str, str]
    port: int
    stop_at: str  # RFC 3339: the provider stops the machine then, whatever the app does
    disk_gb: int = 20
    datacenter: str = ""  # where the storage is: the machine must be there too
    volume_id: str = ""


@dataclass(frozen=True)
class Account:
    balance: float | None  # USD of credit left; None if the provider does not say
    spend_per_hour: float | None  # USD per hour of everything running, as the provider reports it
    balance_source: str  # where the balance comes from, or why it is missing


@dataclass(frozen=True)
class StoredFile:
    key: str
    size: int
    modified: str | None


class GpuProvider(ABC):
    @abstractmethod
    def gpus(self, datacenter: str | None = None) -> list[GpuType]: ...

    @abstractmethod
    def launch(self, spec: WorkerLaunch) -> Pod: ...

    @abstractmethod
    def pod(self, pod_id: str) -> Pod | None:
        """None once the pod no longer exists."""

    @abstractmethod
    def pods(self) -> list[Pod]: ...

    @abstractmethod
    def terminate(self, pod_id: str) -> None:
        """End the pod and its billing now. Its storage volume stays."""

    @abstractmethod
    def account(self) -> Account: ...

    @abstractmethod
    def worker_url(self, pod: Pod, port: int) -> str:
        """Where the worker's HTTP port can be reached from here."""


class RunStorage(ABC):
    """A folder in the cloud the worker sees as a disk. Keys are paths relative to its root."""

    @abstractmethod
    def upload(self, local: Path, key: str, progress: Progress | None = None,
               should_stop: Callable[[], bool] | None = None) -> None: ...

    @abstractmethod
    def download(self, key: str, local: Path, progress: Progress | None = None) -> None: ...

    @abstractmethod
    def stat(self, key: str) -> StoredFile | None: ...

    @abstractmethod
    def list(self, prefix: str = "") -> list[StoredFile]: ...

    @abstractmethod
    def delete(self, key: str) -> None: ...

    @abstractmethod
    def read_text(self, key: str) -> str | None: ...

    @abstractmethod
    def write_text(self, key: str, text: str) -> None: ...

    def put_if_changed(self, local: Path, key: str, progress: Progress | None = None,
                       should_stop: Callable[[], bool] | None = None) -> bool:
        """Upload unless a file of the same size is there already (names carry the content's fingerprint).
        Returns whether it uploaded."""
        have = self.stat(key)
        if have is not None and have.size == local.stat().st_size:
            if progress:
                progress(have.size, have.size)
            return False
        self.upload(local, key, progress, should_stop)
        return True


class WorkerStorage(RunStorage):
    """The disk of the worker's own machine, through its HTTP port: for a machine without a network volume.
    Files go in parts small enough for the provider's proxy, which ends requests after about 100 seconds."""

    PART = 16 << 20
    TRIES = 4

    def __init__(self, url: str, token: str, client: Any = None) -> None:
        import httpx

        self.url = url.rstrip("/")
        self.http = client or httpx.Client(timeout=90.0, headers={"Authorization": f"Bearer {token}"})

    def _call(self, method: str, path: str, **kw: Any) -> Any:
        import httpx

        last: Exception | None = None
        for attempt in range(self.TRIES):
            try:
                r = self.http.request(method, self.url + path, **kw)
            except httpx.HTTPError as exc:
                last = exc
            else:
                if r.status_code < 500:
                    return r
                last = ProviderError(f"The machine answered {r.status_code}")
            if attempt < self.TRIES - 1:
                import time

                time.sleep(2 * (attempt + 1))
        raise ProviderError(f"The machine could not be reached: {last}")

    def _ok(self, r: Any) -> Any:
        if r.status_code >= 400:
            raise ProviderError(f"The machine refused ({r.status_code}): {r.text[:200]}")
        return r

    def health(self) -> bool:
        try:
            return self._call("GET", "/health").status_code == 200
        except ProviderError:
            return False

    def upload(self, local: Path, key: str, progress: Progress | None = None,
               should_stop: Callable[[], bool] | None = None) -> None:
        total = local.stat().st_size
        with local.open("rb") as f:
            offset = 0
            while True:
                if should_stop and should_stop():
                    raise InterruptedError("Upload stopped")
                part = f.read(self.PART)
                if not part and offset:
                    break
                self._ok(self._call("PUT", f"/files/{key}", params={"offset": offset}, content=part))
                offset += len(part)
                if progress:
                    progress(offset, total)
                if not part or offset >= total:
                    break

    def download(self, key: str, local: Path, progress: Progress | None = None) -> None:
        have = self.stat(key)
        if have is None:
            raise ProviderError(f"The machine has no {key}")
        local.parent.mkdir(parents=True, exist_ok=True)
        tmp = local.with_name(local.name + ".part")
        with tmp.open("wb") as f:
            offset = 0
            while offset < have.size:
                r = self._ok(self._call("GET", f"/files/{key}", params={"offset": offset, "length": self.PART}))
                if not r.content:
                    break
                f.write(r.content)
                offset += len(r.content)
                if progress:
                    progress(offset, have.size)
        tmp.replace(local)

    def stat(self, key: str) -> StoredFile | None:
        r = self._call("GET", f"/stat/{key}")
        if r.status_code == 404:
            return None
        d = self._ok(r).json()
        return StoredFile(key, int(d["size"]), None)

    def list(self, prefix: str = "") -> list[StoredFile]:
        return [StoredFile(d["key"], int(d["size"]), None)
                for d in self._ok(self._call("GET", "/list", params={"prefix": prefix})).json()]

    def delete(self, key: str) -> None:
        self._ok(self._call("DELETE", f"/files/{key}"))

    def read_text(self, key: str) -> str | None:
        r = self._call("GET", f"/files/{key}")
        if r.status_code == 404:
            return None
        return self._ok(r).content.decode("utf-8")

    def write_text(self, key: str, text: str) -> None:
        self._ok(self._call("PUT", f"/files/{key}", params={"offset": 0}, content=text.encode("utf-8")))

    def start(self) -> None:
        self._ok(self._call("POST", "/start"))

    def finish(self) -> None:
        self._ok(self._call("POST", "/finish"))
