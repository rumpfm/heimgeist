"""RunPod: pods with GPUs through the REST API v2, files through the S3-compatible API of a network volume.

API reference: https://docs.runpod.io/api-reference-v2/overview. The credit balance is not part of the REST API;
it is read from the older GraphQL API (``myself { clientBalance currentSpendPerHr }``), which RunPod retires in
early 2027. Without it the balance is shown as unknown, with a link to the billing page.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from heimgeist.remote.provider import (
    Account,
    GpuProvider,
    GpuType,
    Pod,
    Progress,
    ProviderError,
    RunStorage,
    StoredFile,
    WorkerLaunch,
)

API = "https://api.runpod.io/v2"
GRAPHQL = "https://api.runpod.io/graphql"
BILLING_URL = "https://console.runpod.io/user/billing"
CONSOLE_URL = "https://console.runpod.io"
MOUNT = "/workspace"  # where the network volume appears inside the pod
POD_PREFIX = "heimgeist-"  # pods Heimgeist starts are named so
# Datacenters whose network volumes offer the S3-compatible API (https://docs.runpod.io/storage/s3-api).
S3_DATACENTERS = ("EU-CZ-1", "EU-RO-1", "EUR-IS-1", "EUR-NO-1", "US-CA-2", "US-GA-2", "US-IL-1", "US-KS-2",
                  "US-MD-1", "US-MO-1", "US-MO-2", "US-NC-1", "US-NC-2", "US-NE-1", "US-WA-1")
CACHE_SECONDS = 300.0
# The worker image's PyTorch (from uv.lock) is built for CUDA 13: older drivers cannot run it.
MIN_CUDA = "13.0"


def s3_endpoint(datacenter: str) -> str:
    return f"https://s3api-{datacenter.lower()}.runpod.io/"


def _error(r: httpx.Response) -> ProviderError:
    try:
        body = r.json()
        detail = body.get("detail") or body.get("title") or body.get("error") or r.text
    except ValueError:
        detail = r.text
    if r.status_code in (401, 403):
        return ProviderError(f"RunPod did not accept the API key ({r.status_code}): {detail}")
    return ProviderError(f"RunPod answered {r.status_code}: {detail}")


class RunPod(GpuProvider):
    def __init__(self, api_key: str, transport: httpx.BaseTransport | None = None) -> None:
        self.client = httpx.Client(base_url=API, headers={"Authorization": f"Bearer {api_key}"}, timeout=20.0,
                                   transport=transport)
        self.api_key = api_key
        self.transport = transport
        self._cache: dict[str, tuple[float, Any]] = {}
        self._lock = threading.Lock()

    # ---- plumbing --------------------------------------------------------------------------------------

    def _call(self, method: str, path: str, **kw: Any) -> Any:
        try:
            r = self.client.request(method, path, **kw)
        except httpx.HTTPError as exc:
            raise ProviderError(f"RunPod could not be reached: {exc}") from None
        if r.status_code >= 400:
            raise _error(r)
        return r.json() if r.content else None

    def _cached(self, key: str, load: Callable[[], Any]) -> Any:
        with self._lock:
            hit = self._cache.get(key)
            if hit and time.monotonic() - hit[0] < CACHE_SECONDS:
                return hit[1]
        value = load()
        with self._lock:
            self._cache[key] = (time.monotonic(), value)
        return value

    def _paged(self, path: str, key: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        params: dict[str, Any] = {}
        while True:
            page = self._call("GET", path, params=params) or {}
            out += page.get(key) or []
            pag = page.get("pagination") or {}
            if not pag.get("hasNextPage") or not pag.get("nextCursor"):
                return out
            params = {"cursor": pag["nextCursor"]}

    # ---- catalog ---------------------------------------------------------------------------------------

    def gpus(self, datacenter: str | None = None) -> list[GpuType]:
        raw = self._cached("gpus", lambda: self._call(
            "GET", "/catalog/gpus", params={"include": "AVAILABILITY", "product": "POD", "cloud": "SECURE",
                                             "minCudaVersion": MIN_CUDA}))
        out = []
        for g in (raw or {}).get("gpus") or []:
            if not g.get("secure") or g.get("manufacturer") not in (None, "NVIDIA"):
                continue  # on demand in the secure cloud; the trainer needs CUDA
            price = (g.get("price") or {}).get("secure")
            if price is None:
                continue
            if datacenter:
                places = {d.get("id"): d.get("availability") for d in g.get("dataCenters") or []}
                available = places.get(datacenter) not in (None, "NONE")
            else:
                available = g.get("availability") not in (None, "NONE")
            out.append(GpuType(id=g["id"], name=g.get("name") or g["id"], memory_gb=int(g.get("memory") or 0),
                               price_per_hour=float(price), available=available))
        return sorted(out, key=lambda x: (x.price_per_hour, -x.memory_gb))

    def datacenters(self) -> list[dict[str, Any]]:
        raw = self._cached("datacenters", lambda: self._call("GET", "/catalog/datacenters"))
        return (raw or {}).get("dataCenters") or []

    def volume_price(self, datacenter: str, kind: str = "STANDARD") -> float | None:
        """USD per GB and month for a network volume there."""
        for d in self.datacenters():
            if d.get("id") == datacenter:
                p = d.get("networkVolumePrice") or {}
                return p.get("highPerformancePerGbMonth" if kind == "HIGH_PERFORMANCE" else "standardPerGbMonth")
        return None

    def volumes(self) -> list[dict[str, Any]]:
        return self._paged("/network-volumes", "networkVolumes")

    # ---- pods --------------------------------------------------------------------------------------------

    @staticmethod
    def _pod(p: dict[str, Any]) -> Pod:
        gpu = p.get("gpu") or {}
        return Pod(
            id=p["id"], name=p.get("name") or p["id"], status=p.get("status") or "UNKNOWN",
            gpu=gpu.get("id"), gpu_count=int(gpu.get("count") or 0),
            cost_per_hour=float(p["cost"]) if p.get("cost") is not None else None,
            datacenter=p.get("dataCenterId"), created_at=p.get("createdAt"), started_at=p.get("startedAt"),
            stop_at=p.get("stopAt"), image=p.get("image"), ours=(p.get("name") or "").startswith(POD_PREFIX),
            raw=p,
        )

    def launch(self, spec: WorkerLaunch) -> Pod:
        body: dict[str, Any] = {
            "name": spec.name if spec.name.startswith(POD_PREFIX) else POD_PREFIX + spec.name,
            "image": spec.image,
            "gpu": {"id": spec.gpu, "count": 1, "minCudaVersion": MIN_CUDA},
            "cloud": "SECURE",  # on demand, not interruptible
            "env": spec.env,
            "ports": [f"{spec.port}/http"],
            "disk": spec.disk_gb,
            "stopAt": spec.stop_at,
            "restarts": {"policy": "NEVER"},  # a worker that ended must not start over
        }
        if spec.datacenter:
            body["dataCenterIds"] = [spec.datacenter]
        if spec.volume_id:
            body["mounts"] = {"network": [{"volumeId": spec.volume_id, "path": MOUNT}]}
        return self._pod(self._call("POST", "/pods", json=body))

    def pod(self, pod_id: str) -> Pod | None:
        try:
            return self._pod(self._call("GET", f"/pods/{pod_id}"))
        except ProviderError as exc:
            if "404" in str(exc):
                return None
            raise

    def pods(self) -> list[Pod]:
        return [self._pod(p) for p in self._paged("/pods", "pods")]

    def terminate(self, pod_id: str) -> None:
        try:
            self._call("DELETE", f"/pods/{pod_id}")
        except ProviderError as exc:
            if "404" not in str(exc):  # already gone
                raise

    def worker_url(self, pod: Pod, port: int) -> str:
        return f"https://{pod.id}-{port}.proxy.runpod.net"

    # ---- account -------------------------------------------------------------------------------------

    def account(self) -> Account:
        running = [p for p in self.pods() if p.status == "RUNNING" and p.cost_per_hour is not None]
        pods_spend = sum(p.cost_per_hour or 0.0 for p in running)
        try:
            with httpx.Client(timeout=15.0, transport=self.transport) as c:
                r = c.post(GRAPHQL, params={"api_key": self.api_key},
                           json={"query": "query { myself { clientBalance currentSpendPerHr } }"})
            me = ((r.json() or {}).get("data") or {}).get("myself") or {} if r.status_code == 200 else {}
        except (httpx.HTTPError, ValueError):
            me = {}
        balance = me.get("clientBalance")
        spend = me.get("currentSpendPerHr")
        return Account(
            balance=float(balance) if balance is not None else None,
            spend_per_hour=float(spend) if spend is not None else pods_spend,
            balance_source="RunPod's GraphQL API" if balance is not None else
            "RunPod's REST API does not report the balance; see the billing page",
        )


class VolumeStorage(RunStorage):
    """A RunPod network volume through its S3-compatible API: the bucket is the volume, keys are paths on it."""

    PART = 64 << 20

    def __init__(self, user_id: str, secret: str, datacenter: str, volume_id: str, client: Any = None) -> None:
        if client is None:
            import boto3
            from botocore.config import Config

            client = boto3.client("s3", endpoint_url=s3_endpoint(datacenter), region_name=datacenter,
                                  aws_access_key_id=user_id, aws_secret_access_key=secret,
                                  config=Config(retries={"max_attempts": 5, "mode": "standard"},
                                                connect_timeout=15, read_timeout=120))
        self.s3 = client
        self.bucket = volume_id

    def _wrap(self, exc: Exception) -> ProviderError:
        return ProviderError(f"The network volume could not be used: {exc}")

    def upload(self, local: Path, key: str, progress: Progress | None = None,
               should_stop: Callable[[], bool] | None = None) -> None:
        from boto3.s3.transfer import TransferConfig

        total, done = local.stat().st_size, [0]

        def step(n: int) -> None:
            done[0] += n
            if progress:
                progress(done[0], total)
            if should_stop and should_stop():
                raise InterruptedError("Upload stopped")

        try:
            self.s3.upload_file(str(local), self.bucket, key, Callback=step,
                                Config=TransferConfig(multipart_threshold=self.PART, multipart_chunksize=self.PART))
        except InterruptedError:
            raise
        except Exception as exc:  # botocore raises many kinds
            raise self._wrap(exc) from None

    def download(self, key: str, local: Path, progress: Progress | None = None) -> None:
        from boto3.s3.transfer import TransferConfig

        have = self.stat(key)
        total, done = (have.size if have else 0), [0]

        def step(n: int) -> None:
            done[0] += n
            if progress:
                progress(done[0], total)

        local.parent.mkdir(parents=True, exist_ok=True)
        part = local.with_name(local.name + ".part")
        try:
            self.s3.download_file(self.bucket, key, str(part), Callback=step,
                                  Config=TransferConfig(multipart_threshold=self.PART, multipart_chunksize=self.PART))
        except Exception as exc:
            part.unlink(missing_ok=True)
            raise self._wrap(exc) from None
        part.replace(local)

    def stat(self, key: str) -> StoredFile | None:
        try:
            h = self.s3.head_object(Bucket=self.bucket, Key=key)
        except Exception as exc:
            code = str(getattr(exc, "response", {}).get("Error", {}).get("Code", ""))
            if code in ("404", "NoSuchKey", "NotFound"):
                return None
            raise self._wrap(exc) from None
        modified = h.get("LastModified")
        return StoredFile(key, int(h.get("ContentLength") or 0), modified.isoformat() if modified else None)

    def list(self, prefix: str = "") -> list[StoredFile]:
        out: list[StoredFile] = []
        try:
            for page in self.s3.get_paginator("list_objects_v2").paginate(Bucket=self.bucket, Prefix=prefix):
                for o in page.get("Contents") or []:
                    m = o.get("LastModified")
                    out.append(StoredFile(o["Key"], int(o.get("Size") or 0), m.isoformat() if m else None))
        except Exception as exc:
            raise self._wrap(exc) from None
        return out

    def delete(self, key: str) -> None:
        try:
            self.s3.delete_object(Bucket=self.bucket, Key=key)
        except Exception as exc:
            raise self._wrap(exc) from None

    def read_text(self, key: str) -> str | None:
        try:
            return self.s3.get_object(Bucket=self.bucket, Key=key)["Body"].read().decode("utf-8")
        except Exception as exc:
            code = str(getattr(exc, "response", {}).get("Error", {}).get("Code", ""))
            if code in ("404", "NoSuchKey", "NotFound"):
                return None
            raise self._wrap(exc) from None

    def write_text(self, key: str, text: str) -> None:
        try:
            self.s3.put_object(Bucket=self.bucket, Key=key, Body=text.encode("utf-8"))
        except Exception as exc:
            raise self._wrap(exc) from None
