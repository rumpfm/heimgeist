"""Keys of plug-ins, kept in the system's keychain and never in project files.

On macOS the login keychain holds them (through the ``security`` tool). Elsewhere they are kept in a file in
Heimgeist's folder that only the user can read. Tests replace the store with one in memory (``use_memory``).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

from heimgeist import settings

SERVICE = "Heimgeist"


class _Store:
    def get(self, name: str) -> str | None: ...
    def set(self, name: str, value: str) -> None: ...
    def delete(self, name: str) -> None: ...


class _Keychain(_Store):
    """The macOS login keychain: one generic password per key, under the service 'Heimgeist'."""

    def get(self, name: str) -> str | None:
        r = subprocess.run(["security", "find-generic-password", "-s", SERVICE, "-a", name, "-w"],
                           capture_output=True, text=True)
        return r.stdout.rstrip("\n") if r.returncode == 0 else None

    def set(self, name: str, value: str) -> None:
        # The value goes in on standard input (-w last makes `security` ask for it, twice), never as an argument,
        # which other programs could read from the process list. A new session keeps `security` away from a
        # terminal Heimgeist may have been started from, so it reads the answer from the pipe. -U replaces an
        # existing entry.
        if "\n" in value or "\r" in value:
            raise ValueError("A key cannot contain a line break.")
        r = subprocess.run(["security", "add-generic-password", "-U", "-s", SERVICE, "-a", name, "-w"],
                           input=f"{value}\n{value}\n", capture_output=True, text=True, start_new_session=True,
                           timeout=30)
        if r.returncode != 0:
            raise OSError(f"The keychain did not take the key: {r.stderr.strip() or r.returncode}")

    def delete(self, name: str) -> None:
        subprocess.run(["security", "delete-generic-password", "-s", SERVICE, "-a", name],
                       capture_output=True, text=True)


class _File(_Store):
    """A JSON file readable only by the user, for systems without a keychain Heimgeist can use."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock = threading.Lock()

    def _read(self) -> dict[str, str]:
        try:
            return json.loads(self.path.read_text())
        except (OSError, ValueError):
            return {}

    def _write(self, data: dict[str, str]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".part")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(data, f)
        os.replace(tmp, self.path)

    def get(self, name: str) -> str | None:
        with self.lock:
            return self._read().get(name)

    def set(self, name: str, value: str) -> None:
        with self.lock:
            self._write({**self._read(), name: value})

    def delete(self, name: str) -> None:
        with self.lock:
            data = self._read()
            if data.pop(name, None) is not None:
                self._write(data)


class _Memory(_Store):
    def __init__(self) -> None:
        self.data: dict[str, str] = {}

    def get(self, name: str) -> str | None:
        return self.data.get(name)

    def set(self, name: str, value: str) -> None:
        self.data[name] = value

    def delete(self, name: str) -> None:
        self.data.pop(name, None)


_store: _Store | None = None


def _current() -> _Store:
    global _store
    if _store is None:
        _store = _Keychain() if sys.platform == "darwin" else _File(settings.home_dir() / "plugins" / "keys.json")
    return _store


def where() -> str:
    """Where keys are kept, in words."""
    s = _current()
    return "the macOS keychain" if isinstance(s, _Keychain) else "memory" if isinstance(s, _Memory) \
        else "a file only you can read in Heimgeist's folder"


def use_memory() -> None:
    """Keep keys in memory only (tests)."""
    global _store
    _store = _Memory()


def get(name: str) -> str | None:
    return _current().get(name) or None


def set(name: str, value: str) -> None:  # noqa: A001 - the module is used as secrets.set(...)
    _current().set(name, value)


def delete(name: str) -> None:
    _current().delete(name)
