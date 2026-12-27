"""The published worker images: the version tags of a container repository, read from its registry.

Public repositories on GitHub's registry (ghcr.io) and others that speak the OCI distribution API hand out an
anonymous pull token; with it, ``/v2/<repo>/tags/list`` lists the tags. Only version tags (1.2.3) are offered:
``latest`` moves, so a run could not say which trainer it used.

A tag can be moved too, by anyone who can publish to the repository. ``digest`` reads the content digest a tag
names now (sha256:…); machines are started from ``<repo>@<digest>``, which always means the same bytes.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

import httpx

from heimgeist.remote.provider import ProviderError

VERSION = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)$")
CACHE_SECONDS = 600
PAGES = 10  # at most this many pages of tags
MANIFESTS = ", ".join([  # what a tag may name: a list of images per platform, or one image
    "application/vnd.oci.image.index.v1+json",
    "application/vnd.docker.distribution.manifest.list.v2+json",
    "application/vnd.oci.image.manifest.v1+json",
    "application/vnd.docker.distribution.manifest.v2+json",
])
DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")
_cache: dict[str, tuple[float, list[str]]] = {}
_digests: dict[str, tuple[float, str]] = {}


@dataclass(frozen=True)
class ImageRef:
    registry: str  # ghcr.io
    repo: str  # rumpfm/heimgeist-worker
    tag: str  # 0.1.0, or "" if none

    @property
    def name(self) -> str:
        return f"{self.registry}/{self.repo}"


def parse(image: str) -> ImageRef | None:
    """``ghcr.io/owner/name:tag`` → its parts; None for an image without a registry host (e.g. Docker Hub's)."""
    host, _, rest = image.partition("/")
    if not rest or ("." not in host and ":" not in host and host != "localhost"):
        return None
    repo, _, tag = rest.rpartition(":") if ":" in rest.rsplit("/", 1)[-1] else (rest, "", "")
    return ImageRef(host, repo, tag)


def _key(tag: str) -> tuple[int, ...]:
    m = VERSION.match(tag)
    return tuple(int(x) for x in m.groups()) if m else ()


def version_tags(ref: ImageRef, transport: httpx.BaseTransport | None = None) -> list[str]:
    """The repository's version tags, newest first. Raises ProviderError if the registry does not list them,
    e.g. while the repository is private or not published yet."""
    cached = _cache.get(ref.name)
    if cached and time.monotonic() - cached[0] < CACHE_SECONDS:
        return cached[1]
    base = f"https://{ref.registry}"
    try:
        with httpx.Client(transport=transport, timeout=15, follow_redirects=True) as client:
            headers = _auth(client, ref)
            url: str | None = f"{base}/v2/{ref.repo}/tags/list?n=1000"
            tags: list[str] = []
            for _ in range(PAGES):
                if not url:
                    break
                r = client.get(url, headers=headers)
                if r.status_code != 200:
                    raise ProviderError(f"{ref.registry} did not list the tags of {ref.repo} ({r.status_code}).")
                tags += r.json().get("tags") or []
                # The next page, if any: Link: </v2/…/tags/list?n=1000&last=x>; rel="next"
                m = re.search(r'<([^>]+)>;\s*rel="next"', r.headers.get("link", ""))
                url = (m.group(1) if m.group(1).startswith("http") else base + m.group(1)) if m else None
    except httpx.HTTPError as exc:
        raise ProviderError(f"{ref.registry} could not be reached: {exc}") from exc
    out = sorted({t for t in tags if VERSION.match(t)}, key=_key, reverse=True)
    _cache[ref.name] = (time.monotonic(), out)
    return out


def _auth(client: httpx.Client, ref: ImageRef) -> dict[str, str]:
    r = client.get(f"https://{ref.registry}/token", params={"scope": f"repository:{ref.repo}:pull"})
    token = r.json().get("token") if r.status_code == 200 else None
    if not token:
        raise ProviderError(f"{ref.name} is not public, or not published yet.")
    return {"Authorization": f"Bearer {token}"}


def digest(ref: ImageRef, transport: httpx.BaseTransport | None = None) -> str:
    """The content digest the tag names now. Raises ProviderError if the registry has no such tag."""
    key = f"{ref.name}:{ref.tag}"
    cached = _digests.get(key)
    if cached and time.monotonic() - cached[0] < CACHE_SECONDS:
        return cached[1]
    url = f"https://{ref.registry}/v2/{ref.repo}/manifests/{ref.tag}"
    try:
        with httpx.Client(transport=transport, timeout=15, follow_redirects=True) as client:
            headers = {**_auth(client, ref), "Accept": MANIFESTS}
            r = client.head(url, headers=headers)
            if r.status_code == 200 and not r.headers.get("docker-content-digest"):
                r = client.get(url, headers=headers)
    except httpx.HTTPError as exc:
        raise ProviderError(f"{ref.registry} could not be reached: {exc}") from exc
    if r.status_code == 404:
        raise ProviderError(f"{ref.name} has no version {ref.tag}.")
    found = r.headers.get("docker-content-digest", "")
    if r.status_code != 200 or not DIGEST.match(found):
        raise ProviderError(f"{ref.registry} did not say which image {ref.name}:{ref.tag} is ({r.status_code}).")
    _digests[key] = (time.monotonic(), found)
    return found


def forget() -> None:
    _cache.clear()
    _digests.clear()
