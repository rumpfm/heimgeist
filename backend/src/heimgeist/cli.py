"""Command line entry point.

    heimgeist              open the desktop app (native window, no browser)
    heimgeist --dev        backend with auto-reload + window on the Vite dev server (run `npm run dev` too)
    heimgeist serve        backend only, e.g. on a remote GPU machine; open it in a browser
"""

import argparse
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import uvicorn

from heimgeist import settings

DEV_BACKEND_PORT = 8765
VITE_URL = "http://localhost:5173"
WINDOW = {"title": "Heimgeist", "width": 1440, "height": 950, "min_size": (900, 600),
          "text_select": True}  # answers, code and numbers can be selected and copied


def build_app():
    """App factory used by uvicorn (also with --reload)."""
    from heimgeist.api.app import create_app
    from heimgeist.core.project import ProjectStore

    return create_app(ProjectStore(settings.projects_dir()), settings.frontend_dist())


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_until_up(url: str, timeout: float = 20.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            urllib.request.urlopen(url, timeout=1).close()
            return
        except OSError:
            time.sleep(0.1)
    raise SystemExit(f"Heimgeist: {url} did not respond within {timeout:.0f}s")


def _open_window(url: str) -> None:
    import webview

    webview.create_window(url=url, **WINDOW)
    # Not private: the window keeps its open tabs and expanded projects (localStorage) between starts.
    storage = settings.home_dir() / "window"
    storage.mkdir(parents=True, exist_ok=True)
    # Blocks until the window is closed; must run on the main thread (macOS).
    webview.start(private_mode=False, storage_path=str(storage))


def run_app() -> None:
    if not (settings.frontend_dist() / "index.html").is_file():
        raise SystemExit("Heimgeist: the UI is not built yet. Run `npm install && npm run build` in frontend/.")

    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(build_app(), host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{port}"
    _wait_until_up(f"{url}/api/health")
    try:
        _open_window(url)
    finally:
        server.should_exit = True
        thread.join(timeout=5)


def run_dev() -> None:
    src = Path(__file__).resolve().parents[1]
    backend = subprocess.Popen([
        sys.executable, "-m", "uvicorn", "heimgeist.cli:build_app", "--factory",
        "--host", "127.0.0.1", "--port", str(DEV_BACKEND_PORT), "--reload", "--reload-dir", str(src),
    ])
    try:
        _wait_until_up(f"http://127.0.0.1:{DEV_BACKEND_PORT}/api/health")
        print(f"Waiting for the Vite dev server at {VITE_URL} (run `npm run dev` in frontend/)…")
        _wait_until_up(VITE_URL, timeout=120)
        _open_window(VITE_URL)
    finally:
        backend.terminate()
        backend.wait(timeout=10)


def run_server(host: str, port: int) -> None:
    print(f"Heimgeist backend on http://{host}:{port}")
    uvicorn.run("heimgeist.cli:build_app", factory=True, host=host, port=port)


def main() -> None:
    parser = argparse.ArgumentParser(prog="heimgeist", description="Learn to build your own language model.")
    parser.add_argument("--dev", action="store_true",
                        help="Development: auto-reloading backend and a window on the Vite dev server.")
    sub = parser.add_subparsers(dest="command")
    serve = sub.add_parser("serve", help="Run only the backend (no window), e.g. on a remote machine.")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=DEV_BACKEND_PORT)
    sub.add_parser("worker", help="Train one bundle on this machine's GPU (inside the worker image; configured "
                   "by HEIMGEIST_* environment variables).")
    args = parser.parse_args()

    if args.command == "worker":
        from heimgeist.remote.worker import main as worker_main

        worker_main()
        return
    print(f"Heimgeist projects: {settings.projects_dir()}")
    if args.command == "serve":
        run_server(args.host, args.port)
    elif args.dev:
        run_dev()
    else:
        run_app()
