"""Task types: what kind of model a project builds.

For now Heimgeist offers one task, continuing text. The project still records its task, so more can be
added later without changing the project format.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

TaskType = Literal["text_completion"]


class TaskInfo(BaseModel):
    id: TaskType
    title: str
    summary: str
    examples: list[str]


TASKS: dict[str, TaskInfo] = {
    "text_completion": TaskInfo(
        id="text_completion",
        title="Continue text",
        summary="Predict what comes next: the model learns from plain text, one token at a time.",
        examples=["Autocomplete sentences", "Write in the style of Shakespeare", "Complete code"],
    ),
}
