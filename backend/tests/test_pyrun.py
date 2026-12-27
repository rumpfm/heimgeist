"""Code blocks run in a fresh python3 each time; a stopped run leaves no process behind."""

import json
import os
import time

from fastapi.testclient import TestClient

from heimgeist.api.app import create_app
from heimgeist.core import pyrun
from heimgeist.core.project import ProjectStore


def _run(client, code):
    r = client.post("/api/python/run", json={"code": code})
    assert r.status_code == 200
    items = [json.loads(line) for line in r.text.splitlines()]
    return "".join(i.get("text", "") for i in items), items[-1]


def test_every_run_is_a_fresh_python(tmp_path, monkeypatch):
    monkeypatch.setenv("HEIMGEIST_HOME", str(tmp_path))
    client = TestClient(create_app(ProjectStore(tmp_path / "projects")))
    assert client.get("/api/python").json()["version"].startswith("Python 3")

    out, done = _run(client, "x = 41\nprint('x is', x + 1)\nimport os; print(os.getcwd())")
    assert out.splitlines()[0] == "x is 42" and out.splitlines()[1].endswith("python")
    assert done["done"] and done["exit_code"] == 0

    out, done = _run(client, "print(x)")  # nothing is kept from the run before
    assert "NameError" in out and done["exit_code"] == 1


def test_a_stopped_run_ends_its_process(tmp_path, monkeypatch):
    monkeypatch.setenv("HEIMGEIST_HOME", str(tmp_path))
    pid_file = tmp_path / "pid"
    items = pyrun.run(f"import os, time\nopen({str(pid_file)!r}, 'w').write(str(os.getpid()))\n"
                      "print('started', flush=True)\ntime.sleep(60)")
    assert next(items)["start"] and next(items)["text"] == "started\n"
    pid = int(pid_file.read_text())
    items.close()  # what happens when the window stops listening
    time.sleep(0.2)
    try:
        os.kill(pid, 0)
        alive = True
    except ProcessLookupError:
        alive = False
    assert not alive


def test_stop_ends_a_silent_run(tmp_path, monkeypatch):
    monkeypatch.setenv("HEIMGEIST_HOME", str(tmp_path))
    items = pyrun.run("import time\ntime.sleep(60)")  # prints nothing: only Stop can end it early
    run_id = next(items)["id"]
    start = time.perf_counter()
    import threading
    threading.Timer(0.3, lambda: pyrun.stop(run_id)).start()
    done = list(items)[-1]
    assert done["done"] and done["exit_code"] != 0 and time.perf_counter() - start < 5
    assert run_id not in pyrun.RUNNING and not pyrun.stop(run_id)
