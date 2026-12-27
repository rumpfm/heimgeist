"""Plug-ins: the providers Heimgeist can use, with their settings (Plug-ins in the sidebar).

Settings that are not secret (datacenter, volume, image) are kept in ``<home>/plugins/<id>.json``; keys are kept
in the keychain (``secrets``). Both belong to the whole app, not to a project: they describe an account.
"""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel

from heimgeist import __version__, settings
from heimgeist.remote import images, secrets
from heimgeist.remote.provider import ProviderError
from heimgeist.remote.runpod import S3_DATACENTERS, RunPod, VolumeStorage

RUNPOD = "runpod"
WORKER_REPO = "ghcr.io/rumpfm/heimgeist-worker"  # published by .github/workflows/worker-image.yml
DEFAULT_IMAGE = f"{WORKER_REPO}:{__version__}"
# Keys kept in the keychain, by the name the settings page uses.
SECRET_FIELDS = ("api_key", "s3_secret")
RETIRED_SECRETS = ("pod_key",)  # no longer used: removed from the keychain when the settings are next saved


StorageMode = Literal["volume", "direct"]


class RunPodSettings(BaseModel):
    # volume: a network volume through its S3 API keeps the data between runs. direct: no volume and no S3 keys;
    # each run copies its data to the machine's own disk through the worker.
    storage_mode: StorageMode = "volume"
    datacenter: str = ""
    volume_id: str = ""
    s3_user_id: str = ""  # the access key id of the S3 API is the RunPod user id
    image: str = DEFAULT_IMAGE
    # The content digest the image's tag named when it was first used: machines start from <repo>@<digest>, so a
    # tag moved later (by anyone who can publish to the repository) changes nothing until it is accepted.
    image_digest: str = ""
    tested_at: str | None = None
    test_ok: bool | None = None


class RunPodChange(BaseModel):
    """What the settings page sends: secrets only when they change ('' removes one)."""

    storage_mode: StorageMode | None = None
    datacenter: str | None = None
    volume_id: str | None = None
    s3_user_id: str | None = None
    image: str | None = None
    accept_image: bool = False  # pin the image the tag names now (after it was published again)
    api_key: str | None = None
    s3_secret: str | None = None


def _file(plugin: str):  # noqa: ANN202
    return settings.home_dir() / "plugins" / f"{plugin}.json"


def load() -> RunPodSettings:
    try:
        return RunPodSettings(**json.loads(_file(RUNPOD).read_text()))
    except (OSError, ValueError):
        return RunPodSettings()


def save(s: RunPodSettings) -> None:
    f = _file(RUNPOD)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(s.model_dump_json(indent=2))


def _secret_name(field: str) -> str:
    return f"{RUNPOD}.{field}"


def secret(field: str) -> str | None:
    return secrets.get(_secret_name(field))


def change(body: RunPodChange) -> RunPodSettings:
    s = load()
    data = s.model_dump()
    touched = False
    for k in ("storage_mode", "datacenter", "volume_id", "s3_user_id", "image"):
        v = getattr(body, k)
        if v is not None and v.strip() != data[k]:
            data[k], touched = v.strip(), True
    if data["image"] != s.image or body.accept_image:
        data["image_digest"], touched = "", True
    for k in SECRET_FIELDS:
        v = getattr(body, k)
        if v is None:
            continue
        touched = True
        if v.strip():
            secrets.set(_secret_name(k), v.strip())
        else:
            secrets.delete(_secret_name(k))
    if data["datacenter"] and data["datacenter"] not in S3_DATACENTERS:
        raise ValueError(f"{data['datacenter']} offers no S3 API for network volumes. Pick one of: "
                         + ", ".join(S3_DATACENTERS))
    for k in RETIRED_SECRETS:
        secrets.delete(_secret_name(k))
    if touched:  # a changed setting needs a new test
        data["tested_at"], data["test_ok"] = None, None
    s = RunPodSettings(**data)
    save(s)
    return s


def missing() -> list[str]:
    """What is still needed before RunPod can train, in words."""
    s = load()
    out = []
    if not secret("api_key"):
        out.append("API key")
    if s.storage_mode == "direct":
        return out  # the machine's own disk needs nothing else
    if not s.s3_user_id or not secret("s3_secret"):
        out.append("S3 keys")
    if not s.datacenter:
        out.append("datacenter")
    if not s.volume_id:
        out.append("network volume")
    return out


def ready() -> bool:
    return not missing()


def view() -> dict[str, Any]:
    """The settings as the page shows them: whether each key is set, never the key itself."""
    s = load()
    return {
        **s.model_dump(),
        "keys": {k: bool(secret(k)) for k in SECRET_FIELDS},
        "kept_in": secrets.where(),
        "missing": missing(),
        "datacenters": list(S3_DATACENTERS),
        "default_image": DEFAULT_IMAGE,
    }


def provider() -> RunPod:
    key = secret("api_key")
    if not key:
        raise ProviderError("RunPod is not set up: enter the API key under Plug-ins → Configure RunPod.")
    return RunPod(key)


def direct() -> bool:
    """Runs copy their data to the machine's own disk; there is no network volume."""
    return load().storage_mode == "direct"


def storage() -> VolumeStorage:
    s = load()
    if s.storage_mode == "direct":
        raise ProviderError("RunPod is set to use the machine's own disk: there is no network volume. Switch to "
                            "Network volume under Plug-ins → Configure RunPod to keep data there.")
    sec = secret("s3_secret")
    if not (s.s3_user_id and sec and s.datacenter and s.volume_id):
        raise ProviderError("The network volume is not set up: enter the S3 keys, datacenter and volume under "
                            "Plug-ins → Configure RunPod.")
    return VolumeStorage(s.s3_user_id, sec, s.datacenter, s.volume_id)


def test() -> dict[str, Any]:
    """Try everything a run needs: list GPU types with the API key; write, read and delete a small file through
    S3; find the worker image in its registry."""
    s = load()
    result: dict[str, Any] = {"gpu": {"ok": False, "message": ""}, "storage": {"ok": False, "message": ""},
                              "image": _test_image(s)}
    direct_mode = s.storage_mode == "direct"
    try:
        p = provider()
        gpus = p.gpus(None if direct_mode else s.datacenter or None)
        here = [g for g in gpus if g.available]
        result["gpu"] = {"ok": True, "message": f"{len(gpus)} GPU types, {len(here)} available"
                         + (f" in {s.datacenter}" if s.datacenter else "") + " now."}
        if s.volume_id and not direct_mode:
            vols = {v.get("id"): v for v in p.volumes()}
            v = vols.get(s.volume_id)
            if v is None:
                result["gpu"] = {"ok": False, "message": f"The API key sees no network volume {s.volume_id}."}
            elif s.datacenter and v.get("dataCenter") != s.datacenter:
                result["gpu"] = {"ok": False, "message": f"Volume {s.volume_id} is in {v.get('dataCenter')}, "
                                 f"not in {s.datacenter}."}
    except ProviderError as exc:
        result["gpu"]["message"] = str(exc)
    if direct_mode:
        result["storage"] = {"ok": True, "message": "Machine disk only: each run copies its data to its machine; "
                             "there is nothing to test ahead."}
        s.tested_at = datetime.now(UTC).isoformat()
        s.test_ok = result["gpu"]["ok"] and result["image"]["ok"]
        save(s)
        return result
    try:
        st = storage()
        key = f"heimgeist/.test-{uuid.uuid4().hex[:8]}"
        st.write_text(key, "heimgeist")
        ok = st.read_text(key) == "heimgeist"
        st.delete(key)
        result["storage"] = {"ok": ok, "message": "Writing, reading and deleting a file worked." if ok
                             else "A file written to the volume read back differently."}
    except ProviderError as exc:
        result["storage"]["message"] = str(exc)
    s.tested_at = datetime.now(UTC).isoformat()
    s.test_ok = result["gpu"]["ok"] and result["storage"]["ok"] and result["image"]["ok"]
    save(s)
    return result


def _image_note(tag: str) -> str:
    if tag == __version__:
        return "this app's version"
    a, b = images._key(tag), images._key(__version__)
    return "newer than this app" if a > b else "older than this app"


def worker_images() -> dict[str, Any]:
    """The worker images on offer: the published version tags of the worker repository, newest first, plus the
    chosen image if it is not among them. ``error`` says why the registry gave no list."""
    chosen = load().image
    ref = images.parse(WORKER_REPO + ":x")
    assert ref is not None
    error = None
    try:
        tags = images.version_tags(ref)
    except ProviderError as exc:
        tags, error = [], str(exc)
    out = [{"image": f"{WORKER_REPO}:{t}", "tag": t, "note": _image_note(t), "published": True} for t in tags]
    for extra in dict.fromkeys([DEFAULT_IMAGE, chosen]):
        if not any(o["image"] == extra for o in out):
            tag = extra.rpartition(":")[2] if extra.startswith(WORKER_REPO + ":") else ""
            out.append({"image": extra, "tag": tag, "published": False,
                        "note": (_image_note(tag) + ", " if images.VERSION.match(tag) else "") + "not published"})
    return {"images": out, "default": DEFAULT_IMAGE, "repository": WORKER_REPO, "version": __version__,
            "error": error}


def _image_ref(image: str) -> images.ImageRef:
    ref = images.parse(image)
    if ref is None or not ref.tag or "@" in image:
        raise ProviderError(f"{image} names no registry and version, e.g. {DEFAULT_IMAGE}.")
    return ref


def _short(digest: str) -> str:
    return digest[:19]  # sha256: and 12 hex digits, as registries show them


def pinned_image() -> str:
    """What a machine starts from: ``<repo>@<digest>``. The first use pins the digest the tag names then."""
    s = load()
    ref = _image_ref(s.image)
    if not s.image_digest:
        s.image_digest = images.digest(ref)
        save(s)
    return f"{ref.name}@{s.image_digest}"


def _test_image(s: RunPodSettings) -> dict[str, Any]:
    """Whether the chosen version is published, and still the image it was pinned to. Pins it if it was not."""
    try:
        ref = _image_ref(s.image)
        now = images.digest(ref)
    except ProviderError as exc:
        return {"ok": False, "changed": False, "message": f"{exc} Machines could not start from {s.image}."}
    if s.image_digest and now != s.image_digest:
        return {"ok": False, "changed": True, "message":
                f"Version {ref.tag} now names a different image ({_short(now)}…) than when it was first used "
                f"({_short(s.image_digest)}…). Machines keep starting from the first one."}
    s.image_digest = now
    return {"ok": True, "changed": False, "message": f"Version {ref.tag} is published; machines start from "
            f"exactly this image ({_short(now)}…)."}


def summary() -> list[dict[str, Any]]:
    """The Plug-ins section of the sidebar."""
    s = load()
    return [{"id": RUNPOD, "title": "Configure RunPod", "ready": ready(), "tested": bool(s.test_ok)}]
