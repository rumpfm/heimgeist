"""Run a code block from the chat window: every run is a fresh ``python3`` process that runs the code and ends.

Nothing is kept between runs (no names, no imports, no process in the background). The code is passed on
stdin (``python3 -u -``), runs in ``~/Heimgeist/python`` with the rights of the app, and its output (stdout and
stderr, as one stream in the order printed) is handed on line by line as it comes. The process is ended by
``stop`` (the Stop button), when the window stops listening, after ``TIMEOUT_S``, and when the app quits.
It is the user's own machine, and nothing runs unless the user clicks Run.
"""

from __future__ import annotations

import atexit
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Iterator
from typing import Any

from heimgeist import settings

MAX_OUTPUT = 200_000  # characters of output passed on per run; the rest is counted, not sent
TIMEOUT_S = 300
RUNNING: dict[str, subprocess.Popen[str]] = {}  # run id → its process, while it runs


def interpreter() -> str:
    return os.environ.get("HEIMGEIST_PYTHON") or shutil.which("python3") or sys.executable


def info() -> dict[str, Any]:
    try:
        version = subprocess.run([interpreter(), "--version"], capture_output=True, text=True,
                                 timeout=10).stdout.strip() or "python3"
    except (OSError, subprocess.SubprocessError):
        version = "python3 (not found)"
    return {"executable": interpreter(), "version": version, "workdir": str(settings.home_dir() / "python"),
            "timeout_s": TIMEOUT_S}


def run(code: str) -> Iterator[dict[str, Any]]:
    """{start} then {text} pieces as the code prints them, then {done, exit_code, seconds, …}."""
    workdir = settings.home_dir() / "python"
    workdir.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen([interpreter(), "-u", "-"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, cwd=workdir, text=True, errors="replace", bufsize=1,
                            start_new_session=True)  # its own process group: stopping it ends its children too
    run_id = uuid.uuid4().hex
    RUNNING[run_id] = proc
    start = time.perf_counter()
    timed_out = threading.Event()

    def time_up() -> None:
        timed_out.set()
        _kill(proc)

    timer = threading.Timer(TIMEOUT_S, time_up)
    timer.start()
    sent = cut = 0
    try:
        assert proc.stdin is not None and proc.stdout is not None
        try:
            proc.stdin.write(code)
            proc.stdin.close()
        except BrokenPipeError:
            pass
        yield {"start": True, "id": run_id, "executable": interpreter()}
        for line in proc.stdout:
            if sent >= MAX_OUTPUT:
                cut += len(line)
                continue
            piece = line[:MAX_OUTPUT - sent]
            sent += len(piece)
            cut += len(line) - len(piece)
            yield {"text": piece}
        code_ = proc.wait()
        yield {"done": True, "exit_code": code_, "seconds": round(time.perf_counter() - start, 3), "cut": cut,
               "timed_out": timed_out.is_set()}
    finally:  # also when the window stops listening: the process does not outlive its run
        timer.cancel()
        RUNNING.pop(run_id, None)
        _kill(proc)


def stop(run_id: str) -> bool:
    """End a run's process now (its output stream then ends)."""
    proc = RUNNING.pop(run_id, None)
    if proc is None:
        return False
    _kill(proc)
    return True


@atexit.register
def _stop_all() -> None:
    for proc in list(RUNNING.values()):
        _kill(proc)


def _kill(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, 9)
        except (ProcessLookupError, PermissionError):
            proc.kill()
        proc.wait(timeout=5)
