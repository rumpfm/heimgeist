"""Training on a cloud GPU, with a fake provider: its "pod" runs the real worker code on this computer's CPU and its
"network volume" is a folder. Also the RunPod client against recorded answers of the API."""

import json
import shutil
import threading
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from test_data import app, upload  # noqa: F401  (app is a fixture)
from test_model import _wait
from test_training import _project_with_model

from heimgeist.api.app import create_app
from heimgeist.core.jobs import JobManager
from heimgeist.core.project import ProjectStore
from heimgeist.remote import bundle, plugins, session
from heimgeist.remote.provider import Account, GpuProvider, GpuType, Pod, RunStorage, StoredFile, WorkerLaunch
from heimgeist.remote.runpod import RunPod


class FolderStorage(RunStorage):
    def __init__(self, root: Path) -> None:
        self.root = root
        self.uploads: list[str] = []

    def _p(self, key: str) -> Path:
        return self.root / key

    def upload(self, local, key, progress=None, should_stop=None):
        self.uploads.append(key)
        self._p(key).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(local, self._p(key))
        if progress:
            progress(local.stat().st_size, local.stat().st_size)

    def download(self, key, local, progress=None):
        local.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self._p(key), local)

    def stat(self, key):
        p = self._p(key)
        return StoredFile(key, p.stat().st_size, None) if p.is_file() else None

    def list(self, prefix=""):
        keys = [(str(p.relative_to(self.root)), p) for p in sorted(self.root.rglob("*")) if p.is_file()]
        return [StoredFile(k, p.stat().st_size, None) for k, p in keys if k.startswith(prefix)]

    def delete(self, key):
        self._p(key).unlink(missing_ok=True)

    def read_text(self, key):
        p = self._p(key)
        return p.read_text() if p.is_file() else None

    def write_text(self, key, text):
        self._p(key).parent.mkdir(parents=True, exist_ok=True)
        self._p(key).write_text(text)


class FakeProvider(GpuProvider):
    """Pods are threads running the worker's training on the CPU; ``start_worker`` False leaves them idle."""

    def __init__(self, storage: FolderStorage, start_worker: bool = True) -> None:
        self.storage, self.start_worker = storage, start_worker
        self.pods_: dict[str, Pod] = {}
        self.launches: list[WorkerLaunch] = []
        self.terminated: list[str] = []

    def gpus(self, datacenter=None):
        return [GpuType("NVIDIA L4", "L4", 24, 0.39), GpuType("NVIDIA H100 80GB HBM3", "H100 SXM", 80, 2.99)]

    def launch(self, spec):
        self.launches.append(spec)
        pod = Pod(id=f"pod{len(self.launches)}", name=spec.name, status="RUNNING", gpu=spec.gpu, gpu_count=1,
                  cost_per_hour=0.39, datacenter=spec.datacenter, created_at=None, started_at=None,
                  stop_at=spec.stop_at)
        self.pods_[pod.id] = pod
        if self.start_worker:
            root, env = self.storage.root, spec.env
            spec_file = root / env["HEIMGEIST_BUNDLE"]
            data = json.loads(spec_file.read_text())
            data["train_config"]["device"] = "cpu"  # the "GPU" of this fake machine
            spec_file.write_text(json.dumps(data))

            def work():
                bundle.run_bundle(root, spec_file, root / env["HEIMGEIST_OUT"])
                pod.status = "EXITED"

            threading.Thread(target=work, daemon=True).start()
        return pod

    def pod(self, pod_id):
        p = self.pods_.get(pod_id)
        return None if p is None or p.status == "TERMINATED" else p

    def pods(self):
        return list(self.pods_.values())

    def terminate(self, pod_id):
        self.terminated.append(pod_id)
        if pod_id in self.pods_:
            self.pods_[pod_id].status = "TERMINATED"

    def account(self):
        return Account(12.5, 0.39, "test")

    def worker_url(self, pod, port):
        return "http://127.0.0.1:9"  # nothing listens: the session reads the volume instead


@pytest.fixture
def cloud(tmp_path, monkeypatch):
    storage = FolderStorage(tmp_path / "volume")
    provider = FakeProvider(storage)
    plugins.change(plugins.RunPodChange(api_key="key", s3_secret="secret", s3_user_id="user", datacenter="EU-RO-1",
                                        volume_id="vol"))
    monkeypatch.setattr(plugins, "provider", lambda: provider)
    monkeypatch.setattr(plugins, "storage", lambda: storage)
    monkeypatch.setattr(session, "POLL_SECONDS", 0.05)
    monkeypatch.setattr(session, "STORAGE_POLL_SECONDS", 0.1)
    monkeypatch.setattr(session, "POD_POLL_SECONDS", 0.2)
    monkeypatch.setattr("heimgeist.remote.worker.GRACE_SECONDS", 0)
    return provider, storage


def test_settings_keep_keys_out_of_files(tmp_path):
    from heimgeist import settings

    assert plugins.missing() == ["API key", "S3 keys", "datacenter", "network volume"]
    plugins.change(plugins.RunPodChange(api_key="secret-key", s3_user_id="user", s3_secret="s3-secret",
                                        datacenter="EU-RO-1", volume_id="vol"))
    assert plugins.ready()
    view = plugins.view()
    assert view["keys"] == {"api_key": True, "s3_secret": True}
    stored = (settings.home_dir() / "plugins" / "runpod.json").read_text()
    assert "secret-key" not in stored and "s3-secret" not in stored and "secret-key" not in json.dumps(view)
    plugins.change(plugins.RunPodChange(api_key=""))  # an empty key removes it
    assert plugins.missing() == ["API key"]
    with pytest.raises(ValueError, match="S3 API"):
        plugins.change(plugins.RunPodChange(datacenter="US-TX-3"))


def test_cloud_training_end_to_end(app, cloud):  # noqa: F811
    provider, storage = cloud
    client, jobs = app
    pid = _project_with_model(client, jobs)
    _wait(client, jobs, pid, "architecture", {"n_layers": 1, "n_heads": 2})
    base = f"/api/projects/{pid}/steps/training"
    values = {"steps": 40, "batch_size": 8, "device": "runpod"}
    ev = client.post(f"{base}/evaluate", json={"values": values}).json()
    assert not [f for f in ev["findings"] if f["level"] == "error"], ev["findings"]
    gpus = ev["options"]["remote_gpu"]
    assert gpus[0]["label"].startswith("Automatic (L4") and {g["value"] for g in gpus[1:]} == {"NVIDIA L4",
                                                                                            "NVIDIA H100 80GB HBM3"}
    keys = {m["key"] for m in ev["metrics"]}
    assert {"duration", "cost", "hardware"} <= keys

    _wait(client, jobs, pid, "training", values)
    launch = provider.launches[0]
    assert launch.gpu == "NVIDIA L4" and launch.volume_id == "vol" and launch.datacenter == "EU-RO-1"
    assert "HEIMGEIST_TOKEN" in launch.env and launch.stop_at.endswith("Z")
    assert launch.image == f"{plugins.WORKER_REPO}@sha256:{'a' * 64}"  # pinned, not a tag that can move
    assert not [k for k in launch.env if "KEY" in k]  # the machine gets no RunPod key
    ev = client.get(base).json()
    assert ev["run"]["status"] == "fresh"
    curve = next(p for p in ev["report"] if p["type"] == "loss_curve")["data"]
    assert curve["evals"][-1]["valid"] < curve["evals"][0]["valid"]  # it learned, over there
    training = json.loads((Path(client.app.state.projects_root) / pid / "artifacts" / "training"
                           / "training.json").read_text())
    assert training["remote"]["gpu"] == "L4" and training["history"]["steps_done"] == 40
    m = client.get(f"/api/monitor/{pid}").json()
    assert m["status"] == "done" and m["remote"] is None and m["data"]["remote"]["gpu"] == "L4"
    assert len(m["checkpoints"]) == 1  # the final model became a version
    assert provider.terminated == ["pod1"]  # the machine is ended once the results are back
    left = [f.key for f in storage.list("")]
    assert left and all("/files/" in k for k in left)  # inputs stay for the next run, the job's files go

    # a second run copies nothing again: the inputs are on the volume already
    storage.uploads.clear()
    _wait(client, jobs, pid, "training", {**values, "steps": 41})
    assert storage.uploads == []


def test_terminating_the_machine_ends_the_run(app, cloud):  # noqa: F811
    provider, storage = cloud
    provider.start_worker = False  # the machine never trains: only ending it can end the run
    client, jobs = app
    pid = _project_with_model(client, jobs)
    _wait(client, jobs, pid, "architecture", {"n_layers": 1, "n_heads": 2})
    r = client.post(f"/api/projects/{pid}/steps/training/run",
                    json={"values": {"steps": 40, "batch_size": 8, "device": "runpod"}})
    job_id = r.json()["id"]
    deadline = time.monotonic() + 30
    while not client.get(f"/api/monitor/{pid}").json()["remote"] and time.monotonic() < deadline:
        time.sleep(0.05)
    m = client.get(f"/api/monitor/{pid}").json()
    assert m["remote"]["gpu_name"] == "L4" and m["remote"]["price_per_hour"] == 0.39
    pods = client.get("/api/plugins/runpod/pods").json()
    assert pods[0]["ours"] and pods[0]["run"] == pid
    assert client.post(f"/api/monitor/{pid}/terminate").json() == {"terminated": True}
    job = jobs.wait(job_id, 30)
    assert job.status == "failed" and job.error.startswith("The cloud machine was ended.")
    assert client.get(f"/api/monitor/{pid}").json()["remote"] is None  # nothing left running


def test_a_running_machine_is_followed_after_a_restart(tmp_path, cloud, monkeypatch):
    provider, storage = cloud
    jobs = JobManager()
    store = ProjectStore(tmp_path / "projects")
    client = TestClient(create_app(store, cache_dir=tmp_path / "cache", jobs=jobs))
    pid = _project_with_model(client, jobs)
    _wait(client, jobs, pid, "architecture", {"n_layers": 1, "n_heads": 2})
    provider.start_worker = False
    gone = threading.Event()  # this app "goes away": its job stops following the machine
    follow = session.Session.follow

    def vanish(self, note, steps):
        gone.wait(60)
        raise SystemExit

    monkeypatch.setattr(session.Session, "follow", vanish)
    client.post(f"/api/projects/{pid}/steps/training/run",
                json={"values": {"steps": 30, "batch_size": 8, "device": "runpod"}})
    record = store.artifacts_root(pid) / ".remote" / "training"
    deadline = time.monotonic() + 30
    while session.read_note(record) is None and time.monotonic() < deadline:
        time.sleep(0.05)
    note = session.read_note(record)
    # meanwhile the machine trains to the end on its own
    spec_file = storage.root / note["job"] / bundle.SPEC
    data = json.loads(spec_file.read_text())
    data["train_config"]["device"] = "cpu"
    spec_file.write_text(json.dumps(data))
    bundle.run_bundle(storage.root, spec_file, storage.root / note["out"])

    monkeypatch.setattr(session.Session, "follow", follow)
    jobs2 = JobManager()
    client2 = TestClient(create_app(store, cache_dir=tmp_path / "cache", jobs=jobs2))
    job = jobs2.latest(pid, "training")
    assert job is not None  # picked up again at start
    assert jobs2.wait(job.id, 60).status == "done", jobs2.get(job.id).error
    m = client2.get(f"/api/monitor/{pid}").json()
    assert m["status"] == "done" and m["data"]["history"]["steps_done"] == 30 and m["remote"] is None
    assert provider.launches and len(provider.launches) == 1  # followed, not started again
    gone.set()


def test_runpod_client_reads_the_api():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path == "/v2/catalog/gpus":
            return httpx.Response(200, json={"gpus": [
                {"id": "NVIDIA GeForce RTX 4090", "name": "RTX 4090", "manufacturer": "NVIDIA", "memory": 24,
                 "secure": True, "community": True, "price": {"secure": 0.69, "community": 0.34},
                 "dataCenters": [{"id": "EU-RO-1", "availability": "HIGH"}]},
                {"id": "NVIDIA A40", "name": "A40", "manufacturer": "NVIDIA", "memory": 48, "secure": True,
                 "community": False, "price": {"secure": 0.4, "community": 0}, "dataCenters": []},
                {"id": "AMD Instinct MI300X OAM", "name": "MI300X", "manufacturer": "AMD", "memory": 192,
                 "secure": True, "community": False, "price": {"secure": 2.5, "community": 0}},
            ]})
        if request.url.path == "/v2/pods" and request.method == "POST":
            return httpx.Response(201, json={"id": "abc", "name": "heimgeist-x", "status": "PROVISIONING",
                                             "gpu": {"id": "NVIDIA A40", "count": 1}, "cost": 0.4})
        if request.url.path == "/v2/pods" and request.method == "GET":
            return httpx.Response(200, json={"pods": [{"id": "abc", "name": "heimgeist-x", "status": "RUNNING",
                                                       "cost": 0.4}], "pagination": {"hasNextPage": False}})
        if request.url.path == "/v2/pods/gone":
            return httpx.Response(404, json={"title": "Not Found"})
        if request.url.path == "/graphql":
            return httpx.Response(200, json={"data": {"myself": {"clientBalance": 23.5, "currentSpendPerHr": 0.4}}})
        return httpx.Response(404)

    rp = RunPod("key", transport=httpx.MockTransport(handler))
    gpus = rp.gpus("EU-RO-1")
    assert [(g.name, g.available) for g in gpus] == [("A40", False), ("RTX 4090", True)]  # no AMD: needs CUDA
    pod = rp.launch(WorkerLaunch(name="x", image="img", gpu="NVIDIA A40", env={"A": "1"}, port=8000,
                                 stop_at="2027-01-01T00:00:00Z", datacenter="EU-RO-1", volume_id="vol"))
    body = json.loads(seen[-1].content)
    assert body["name"] == "heimgeist-x" and body["cloud"] == "SECURE" and body["ports"] == ["8000/http"]
    assert body["mounts"] == {"network": [{"volumeId": "vol", "path": "/workspace"}]}
    assert body["restarts"] == {"policy": "NEVER"} and body["dataCenterIds"] == ["EU-RO-1"]
    assert seen[-1].headers["authorization"] == "Bearer key"
    assert pod.id == "abc" and pod.ours and pod.cost_per_hour == 0.4
    assert rp.pod("gone") is None
    acc = rp.account()
    assert acc.balance == 23.5 and acc.spend_per_hour == 0.4
    assert rp.worker_url(pod, 8000) == "https://abc-8000.proxy.runpod.net"


def test_balance_unknown_without_graphql():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v2/pods":
            return httpx.Response(200, json={"pods": [{"id": "a", "status": "RUNNING", "cost": 0.5},
                                                      {"id": "b", "status": "EXITED", "cost": 0.7}]})
        return httpx.Response(410)

    acc = RunPod("key", transport=httpx.MockTransport(handler)).account()
    assert acc.balance is None and acc.spend_per_hour == 0.5 and "billing" in acc.balance_source


def test_stopping_a_cloud_run_keeps_the_model_and_a_checkpoint(app, cloud, monkeypatch):  # noqa: F811
    monkeypatch.setattr(bundle, "STOP_CHECK_SECONDS", 0.1)
    client, jobs = app
    pid = _project_with_model(client, jobs)
    _wait(client, jobs, pid, "architecture", {"n_layers": 1, "n_heads": 2})
    r = client.post(f"/api/projects/{pid}/steps/training/run",
                    json={"values": {"steps": 100_000, "batch_size": 4, "device": "runpod"}})
    job_id = r.json()["id"]
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        data = client.get(f"/api/monitor/{pid}").json()["data"]
        if data and data["history"]["steps_done"] > 5:
            break
        time.sleep(0.05)
    assert data["remote"]["gpu"] == "L4"  # the live view says where it trains
    client.post(f"/api/jobs/{job_id}/cancel")
    job = jobs.wait(job_id, 60)
    assert job.status == "done", job.error
    m = client.get(f"/api/monitor/{pid}").json()
    assert m["status"] == "stopped" and m["resume"]["step"] > 5  # it can continue, here or there
    assert m["checkpoints"][0]["kind"] == "stopped"


def test_worker_answers_on_its_port_and_stops(app, cloud, monkeypatch):  # noqa: F811
    import socket

    from heimgeist.remote import worker

    provider, storage = cloud
    provider.start_worker = False  # the worker below runs the bundle instead
    client, jobs = app
    pid = _project_with_model(client, jobs)
    _wait(client, jobs, pid, "architecture", {"n_layers": 1, "n_heads": 2})
    client.post(f"/api/projects/{pid}/steps/training/run",
                json={"values": {"steps": 100_000, "batch_size": 4, "device": "runpod"}})
    deadline = time.monotonic() + 30
    while not provider.launches and time.monotonic() < deadline:
        time.sleep(0.05)
    env = provider.launches[0].env
    spec_file = storage.root / env["HEIMGEIST_BUNDLE"]
    data = json.loads(spec_file.read_text())
    data["train_config"]["device"] = "cpu"
    spec_file.write_text(json.dumps(data))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    for k, v in {**env, "HEIMGEIST_ROOT": str(storage.root), "HEIMGEIST_PORT": str(port)}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(bundle, "STOP_CHECK_SECONDS", 0.1)
    done = threading.Thread(target=worker.main, daemon=True)
    done.start()
    url, auth = f"http://127.0.0.1:{port}", {"Authorization": f"Bearer {env['HEIMGEIST_TOKEN']}"}
    status = None
    while time.monotonic() < deadline + 30:
        try:
            r = httpx.get(f"{url}/status", headers=auth, timeout=2)
            status = r.json()
            if (status.get("history") or {}).get("steps_done", 0) > 3:
                break
        except httpx.HTTPError:
            pass
        time.sleep(0.1)
    assert status and status["history"]["steps_done"] > 3
    assert httpx.get(f"{url}/status", timeout=2).status_code == 401  # no token, no answer
    assert httpx.get(f"{url}/status", headers={"Authorization": "Bearer wrong"}, timeout=2).status_code == 401
    assert httpx.post(f"{url}/stop", headers=auth, timeout=2).json() == {"stopping": True}
    done.join(60)
    assert not done.is_alive()
    out = storage.root / env["HEIMGEIST_OUT"]
    assert json.loads((out / bundle.DONE).read_text())["status"] == "stopped"
    assert (out / bundle.MODEL).is_file() and (out / bundle.CHECKPOINT).is_file()


class DirectProvider(FakeProvider):
    """Machines without a network volume: each runs the real worker program on its own folder and port."""

    def __init__(self, root: Path) -> None:
        super().__init__(FolderStorage(root / "unused"))
        self.root = root

    def launch(self, spec):
        import socket

        from heimgeist.remote import worker

        assert not spec.volume_id and spec.env["HEIMGEIST_MODE"] == "direct"
        self.launches.append(spec)
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        pod = Pod(id=f"pod{len(self.launches)}", name=spec.name, status="RUNNING", gpu=spec.gpu, gpu_count=1,
                  cost_per_hour=0.39, datacenter="EU-RO-1", created_at=None, started_at=None, stop_at=spec.stop_at)
        pod.raw["port"] = port
        self.pods_[pod.id] = pod
        disk, env = self.root / pod.id, spec.env

        def run():
            worker.serve(disk, disk / env["HEIMGEIST_BUNDLE"], disk / env["HEIMGEIST_OUT"],
                         token=env["HEIMGEIST_TOKEN"], port=port, direct=True, device="cpu")
            pod.status = "EXITED"

        threading.Thread(target=run, daemon=True).start()
        return pod

    def worker_url(self, pod, port):
        return f"http://127.0.0.1:{self.pods_[pod.id].raw['port']}"


def test_training_on_the_machines_own_disk(app, tmp_path, monkeypatch):  # noqa: F811
    provider = DirectProvider(tmp_path / "machines")
    plugins.change(plugins.RunPodChange(api_key="key", storage_mode="direct"))
    assert plugins.ready() and plugins.missing() == []  # no S3 keys, datacenter or volume needed
    monkeypatch.setattr(plugins, "provider", lambda: provider)
    monkeypatch.setattr(session, "POLL_SECONDS", 0.05)
    monkeypatch.setattr(session, "STORAGE_POLL_SECONDS", 0.1)
    monkeypatch.setattr(session, "POD_POLL_SECONDS", 0.2)
    monkeypatch.setattr(session, "READY_POLL_SECONDS", 0.05)
    client, jobs = app
    pid = _project_with_model(client, jobs)
    _wait(client, jobs, pid, "architecture", {"n_layers": 1, "n_heads": 2})
    values = {"steps": 40, "batch_size": 8, "device": "runpod"}
    ev = client.post(f"/api/projects/{pid}/steps/training/evaluate", json={"values": values}).json()
    assert not [f for f in ev["findings"] if f["level"] == "error"], ev["findings"]
    assert any("own disk" in f["message"] for f in ev["findings"])
    _wait(client, jobs, pid, "training", values)
    launch = provider.launches[0]
    assert launch.disk_gb >= 20 and not launch.datacenter
    m = client.get(f"/api/monitor/{pid}").json()
    assert m["status"] == "done" and m["data"]["history"]["steps_done"] == 40 and m["remote"] is None
    assert len(m["checkpoints"]) == 1
    assert provider.terminated == ["pod1"]  # ended only after its results came back
    # the volume's pages say there is no volume, rather than failing
    r = client.get("/api/plugins/runpod/files")
    assert r.status_code == 502 and "own disk" in r.json()["detail"]


def test_worker_images_are_listed_from_the_registry():
    import httpx

    from heimgeist.remote import images, plugins

    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        if request.url.path == "/token":
            assert request.url.params["scope"] == "repository:someone/worker:pull"
            return httpx.Response(200, json={"token": "t"})
        assert request.headers["authorization"] == "Bearer t"
        if "last" not in request.url.params:
            return httpx.Response(200, json={"tags": ["0.1.0", "latest", "0.10.0"]},
                                  headers={"link": '</v2/someone/worker/tags/list?n=1000&last=0.10.0>; rel="next"'})
        return httpx.Response(200, json={"tags": ["0.2.0", "sha-abc"]})

    ref = images.parse("ghcr.io/someone/worker:0.2.0")
    assert ref == images.ImageRef("ghcr.io", "someone/worker", "0.2.0")
    assert images.parse("ubuntu:22.04") is None
    tags = images.version_tags(ref, httpx.MockTransport(handler))
    assert tags == ["0.10.0", "0.2.0", "0.1.0"]  # versions only, newest first, both pages
    assert seen.count("/token") == 1

    def denied(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"errors": [{"code": "DENIED"}]})

    with pytest.raises(plugins.ProviderError, match="not public"):
        images.version_tags(images.ImageRef("ghcr.io", "someone/private", ""), httpx.MockTransport(denied))

    # The window's list: this app's version is published (see conftest); a chosen unpublished image stays listed.
    plugins.change(plugins.RunPodChange(image=f"{plugins.WORKER_REPO}:9.9.9"))
    listed = {o["image"]: o for o in plugins.worker_images()["images"]}
    assert listed[plugins.DEFAULT_IMAGE]["published"] and listed[plugins.DEFAULT_IMAGE]["note"] == "this app's version"
    assert listed[f"{plugins.WORKER_REPO}:9.9.9"]["note"] == "newer than this app, not published"


def test_machines_start_from_the_pinned_image(monkeypatch):
    import time

    import httpx

    from heimgeist.remote import images

    first, moved = "sha256:" + "a" * 64, "sha256:" + "b" * 64
    assert plugins.load().image_digest == ""
    assert plugins.pinned_image() == f"{plugins.WORKER_REPO}@{first}"  # the first use pins it
    assert plugins.load().image_digest == first

    # The tag is published again with other contents: machines keep the pinned image, the test says so.
    images._digests[plugins.DEFAULT_IMAGE] = (time.monotonic(), moved)
    assert plugins.pinned_image() == f"{plugins.WORKER_REPO}@{first}"
    checked = plugins._test_image(plugins.load())
    assert checked["ok"] is False and checked["changed"] and "sha256:aaaa" in checked["message"]
    plugins.change(plugins.RunPodChange(accept_image=True))
    assert plugins.pinned_image() == f"{plugins.WORKER_REPO}@{moved}"

    # Choosing another version drops the pin; one that is not published cannot start a machine.
    plugins.change(plugins.RunPodChange(image=f"{plugins.WORKER_REPO}:9.9.9"))
    assert plugins.load().image_digest == ""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/token":
            return httpx.Response(200, json={"token": "t"})
        assert request.method == "HEAD" and "index" in request.headers["accept"]
        return httpx.Response(404)

    real = images.digest
    monkeypatch.setattr(images, "digest", lambda ref: real(ref, httpx.MockTransport(handler)))
    with pytest.raises(plugins.ProviderError, match="no version 9.9.9"):
        plugins.pinned_image()
    assert plugins._test_image(plugins.load())["ok"] is False
