"""Progress reporting and cancellation for long-running work (downloads, data preparation, training)."""

from __future__ import annotations

from typing import Any, Protocol


class Cancelled(Exception):
    """Raised inside a job when the user cancelled it."""


class Progress(Protocol):
    def __call__(self, fraction: float | None, message: str, live: list[dict[str, Any]] | None = None) -> None:
        """Report progress (0..1, or None if unknown) and optionally live result panels. Raises Cancelled
        when the job was cancelled."""


def no_progress(fraction: float | None, message: str, live: list[dict[str, Any]] | None = None) -> None:
    pass


def scaled(progress: Progress, start: float, end: float) -> Progress:
    """Map a sub-task's 0..1 onto [start, end] of the parent's progress."""

    def report(fraction: float | None, message: str, live: list[dict[str, Any]] | None = None) -> None:
        progress(None if fraction is None else start + (end - start) * fraction, message, live)

    return report

