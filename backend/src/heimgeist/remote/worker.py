"""``heimgeist worker``: the program on a rented GPU machine. It trains one bundle and ends.

It is configured by environment variables, so the container image needs no command line:

    HEIMGEIST_ROOT    where the files are (default /workspace)
    HEIMGEIST_BUNDLE  the spec.json to train, from the root
    HEIMGEIST_OUT     the folder for the results, from the root
    HEIMGEIST_TOKEN   the password the app uses for the HTTP port
    HEIMGEIST_PORT    the HTTP port (default 8000)
    HEIMGEIST_MODE    volume (default): the files are on a network volume mounted at the root, training starts at
                      once. direct: the machine's own disk; the app sends the files through the HTTP port, says
                      when to start, and fetches the results the same way before the machine ends.
    HEIMGEIST_DEVICE  train on this device instead of the spec's (e.g. cpu, to try a worker without a GPU)

While it trains it answers on the HTTP port: GET /status (the history so far), POST /stop (stop at the next step
and keep the model). The same status is written to the results folder, so the app can follow the run through
the storage as well, and read how it ended after the machine is gone.

When it is done (volume: training ended; direct: the app fetched the results and said /finish) the worker exits,
and the pod, started never to restart, stops; the app deletes it. The machine is given no RunPod key: whoever can
look into it finds nothing that spends the account's credit.
"""

from __future__ import annotations

import hmac
import json
import os
import threading
import time
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import Response

from heimgeist.remote import bundle

GRACE_SECONDS = 20  # the app may still ask for the last status before the machine goes
START_WAIT_SECONDS = 2 * 3600  # direct: a machine the app never tells to start ends after this long
CHUNK_MAX = 64 << 20  # the largest part of a file sent or fetched in one request


def _app(root: Path, out: Path, token: str, stop: threading.Event, start: threading.Event,
         finish: threading.Event):  # noqa: ANN202
    app = FastAPI(title="Heimgeist worker")

    def check(authorization: str | None) -> None:
        if not token or not authorization or not hmac.compare_digest(authorization, f"Bearer {token}"):
            raise HTTPException(401, "Wrong or missing token")

    def path_of(key: str) -> Path:
        p = (root / key).resolve()
        if not p.is_relative_to(root.resolve()) or p == root.resolve():
            raise HTTPException(400, "Path outside the worker's folder")
        return p

    @app.get("/health")
    def health() -> dict[str, bool]:
        return {"ok": True, "started": start.is_set()}

    @app.get("/status")
    def status(authorization: str | None = Header(None)) -> dict:
        check(authorization)
        try:
            data = json.loads((out / bundle.STATUS).read_text())
        except (OSError, ValueError):
            data = {"message": "Getting ready…", "history": None}
        done = out / bundle.DONE
        if done.is_file():
            data["done"] = json.loads(done.read_text())
        return data

    @app.post("/stop")
    def stop_now(authorization: str | None = Header(None)) -> dict[str, bool]:
        check(authorization)
        stop.set()
        return {"stopping": True}

    # ---- files, for a machine without a network volume ---------------------------------------------------

    @app.put("/files/{key:path}")
    async def put_part(key: str, request: Request, offset: int = 0,
                       authorization: str | None = Header(None)) -> dict[str, int]:
        """Write one part of a file at ``offset``; the first part (offset 0) starts the file over."""
        check(authorization)
        p = path_of(key)
        data = await request.body()
        if len(data) > CHUNK_MAX:
            raise HTTPException(413, "Part too large")
        p.parent.mkdir(parents=True, exist_ok=True)
        if offset == 0:
            p.write_bytes(b"")
        elif not p.is_file() or p.stat().st_size != offset:
            raise HTTPException(409, f"The file has {p.stat().st_size if p.is_file() else 0} bytes, not {offset}")
        with p.open("r+b") as f:
            f.seek(offset)
            f.write(data)
        return {"size": p.stat().st_size}

    @app.get("/files/{key:path}")
    def get_part(key: str, offset: int = 0, length: int = CHUNK_MAX,
                 authorization: str | None = Header(None)) -> Response:
        check(authorization)
        p = path_of(key)
        if not p.is_file():
            raise HTTPException(404, "No such file")
        with p.open("rb") as f:
            f.seek(offset)
            data = f.read(min(length, CHUNK_MAX))
        return Response(data, media_type="application/octet-stream")

    @app.get("/stat/{key:path}")
    def stat(key: str, authorization: str | None = Header(None)) -> dict:
        check(authorization)
        p = path_of(key)
        if not p.is_file():
            raise HTTPException(404, "No such file")
        return {"key": key, "size": p.stat().st_size, "modified": p.stat().st_mtime}

    @app.get("/list")
    def listing(prefix: str = "", authorization: str | None = Header(None)) -> list[dict]:
        check(authorization)
        out_ = []
        for p in sorted(root.rglob("*")):
            if p.is_file():
                key = p.relative_to(root).as_posix()
                if key.startswith(prefix):
                    out_.append({"key": key, "size": p.stat().st_size, "modified": p.stat().st_mtime})
        return out_

    @app.delete("/files/{key:path}")
    def delete(key: str, authorization: str | None = Header(None)) -> dict[str, bool]:
        check(authorization)
        path_of(key).unlink(missing_ok=True)
        return {"deleted": True}

    @app.post("/start")
    def start_now(authorization: str | None = Header(None)) -> dict[str, bool]:
        """The files are here: train."""
        check(authorization)
        start.set()
        return {"started": True}

    @app.post("/finish")
    def finish_now(authorization: str | None = Header(None)) -> dict[str, bool]:
        """The app has the results: the machine may end."""
        check(authorization)
        finish.set()
        return {"finishing": True}

    return app


def main() -> None:
    env = os.environ
    root = Path(env.get("HEIMGEIST_ROOT", "/workspace"))
    serve(root, root / env["HEIMGEIST_BUNDLE"], root / env["HEIMGEIST_OUT"], token=env.get("HEIMGEIST_TOKEN", ""),
          port=int(env.get("HEIMGEIST_PORT", "8000")), direct=env.get("HEIMGEIST_MODE", "volume") == "direct",
          device=env.get("HEIMGEIST_DEVICE") or None)


def serve(root: Path, spec: Path, out: Path, *, token: str, port: int, direct: bool, device: str | None) -> None:
    """Answer on the port, train the bundle (in direct mode once the files are here) and end."""
    out.mkdir(parents=True, exist_ok=True)
    stop, start, finish = threading.Event(), threading.Event(), threading.Event()

    import uvicorn

    app = _app(root, out, token, stop, start, finish)
    server = uvicorn.Server(uvicorn.Config(app, host="0.0.0.0", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    if direct and not start.wait(START_WAIT_SECONDS):
        print("The app never sent the files; ending.")
    else:
        outcome = bundle.run_bundle(root, spec, out, should_stop=stop.is_set, device=device)
        print(f"Training {outcome}.")
        if direct:  # the results exist only here: wait until the app has them (the pod's end time still holds)
            finish.wait()
        else:
            time.sleep(GRACE_SECONDS)
    server.should_exit = True
