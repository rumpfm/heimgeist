"""The step framework.

A *step* is one stage of the guided pipeline (data, tokenizer, ...). Each step
declares a pydantic ``Config`` model. That model is the single source of truth
for the step's parameters: the GUI renders its form from the JSON schema, and
the help texts, ranges, grouping and visibility rules all live in the schema.

On top of the config a step can implement three hooks, all of which receive the
effective configs of every other step via :class:`StepContext`:

* ``check``     -> findings (errors, warnings, tips) about the current choices
* ``recommend`` -> suggested values with a reason
* ``derive``    -> computed metrics shown next to the form (parameter count, ...)

Steps that produce something (a cleaned corpus, a trained tokenizer, ...) also set
``runnable`` and implement:

* ``run``    -> does the work in a background job and writes files into its output folder
* ``report`` -> turns those files into panels (charts, tables) for the GUI
* ``query``  -> answers paged requests from the GUI, e.g. browsing sentence pairs
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

if TYPE_CHECKING:
    from heimgeist.core.progress import Progress
    from heimgeist.core.project import Project


def param(
    default: Any,
    *,
    label: str,
    help: str,
    group: str = "General",
    advanced: bool = False,
    visible_if: dict[str, list[Any]] | None = None,
    unit: str | None = None,
    tasks: Iterable[str] | None = None,
    kinds: Iterable[str] | None = None,
    widget: str | None = None,
    accept: str | None = None,
    **constraints: Any,
) -> Any:
    """Declare a step parameter with the metadata the GUI needs.

    ``visible_if`` maps another field name to the values for which this field is
    shown, e.g. ``{"model_type": ["encoder_decoder"]}``. ``tasks`` limits the field to
    some task types. ``widget`` asks for a special control (e.g. "files" for uploads).
    Fields whose choices depend on the data (column names) get them at runtime from
    ``Step.options``.
    """
    extra: dict[str, Any] = {"x-group": group, "x-advanced": advanced}
    if visible_if:
        extra["x-visible-if"] = visible_if
    if unit:
        extra["x-unit"] = unit
    if tasks is not None:
        extra["x-tasks"] = list(tasks)
    if kinds:
        extra["x-kinds"] = list(kinds)
    if accept:
        extra["x-accept"] = accept
    if widget:
        extra["x-widget"] = widget
    return Field(default, title=label, description=help, json_schema_extra=extra, **constraints)


class StepConfig(BaseModel):
    model_config = ConfigDict(extra="ignore", validate_assignment=True)


Level = Literal["error", "warning", "info", "tip"]


class Finding(BaseModel):
    level: Level
    message: str
    params: list[str] = []
    fix: dict[str, Any] | None = None  # values that would resolve the finding


class Recommendation(BaseModel):
    param: str
    value: Any
    reason: str


class Option(BaseModel):
    """A runtime choice for a field, e.g. a column of the user's data."""

    value: Any
    label: str
    hint: str | None = None
    description: str | None = None  # longer text, shown when the choice is rendered as a card
    default: bool = False  # ticked in a checklist while the user has not chosen
    example: str | None = None  # a short sample (e.g. of a file layout), shown in monospace
    resolved: Any = None  # for the automatic choice of a number: the value it stands for, shown in the field
    why: str | None = None  # for the automatic choice: why Heimgeist picks it, shown behind the field's "?"


class Substep(BaseModel):
    """A part of a step that the user completes before the next one opens (e.g. "Data source")."""

    id: str
    title: str
    summary: str
    help: str = ""  # a longer explanation, shown in the assistant column on request
    groups: list[str] = []  # config groups whose fields belong here
    final: bool = False  # the part with the run and its results
    kinds: list[str] | None = None  # only in projects of these kinds (None: every kind)


class SubstepState(BaseModel):
    id: str
    title: str
    summary: str
    help: str = ""
    fields: list[str]
    final: bool
    errors: int
    warnings: int
    blocked: str | None = None  # why "Continue" is not possible yet


class Metric(BaseModel):
    key: str
    label: str
    value: float | int | str
    unit: str | None = None
    help: str | None = None  # a longer explanation, behind a "?"
    formula: str | None = None  # how the number comes about, shown with it


class Panel(BaseModel):
    """One block of a step's results. ``type`` selects the GUI component that renders ``data``."""

    type: str  # metrics, funnel, histograms, coverage, top_words, chars, records, note, ...
    title: str
    help: str | None = None
    data: dict[str, Any] = {}
    substep: str | None = None  # show only in this substep (None: wherever the step shows its guide)


@dataclass
class StepContext:
    """What a step may know about the rest of the project."""

    project: Project
    configs: dict[str, StepConfig] = field(default_factory=dict)
    uploads_dir: Path | None = None  # the project's uploaded files
    cache_dir: Path = field(default_factory=lambda: Path("."))  # shared downloads
    artifacts_dir: Path | None = None  # outputs of the project's steps, one folder per step
    projects_root: Path | None = None  # all projects (a fine-tune project picks its base model there)
    model_locked: bool = False  # the model settings are fixed since the project's first training (model_lock.py)

    def config(self, step_id: str) -> Any:
        return self.configs.get(step_id)

    def output(self, step_id: str) -> Path | None:
        """Folder with a finished output of an earlier step, or None if it has not been run."""
        if self.artifacts_dir is None:
            return None
        d = self.artifacts_dir / step_id
        return d if (d / "meta.json").is_file() else None

    def output_outdated(self, step_id: str) -> bool:
        """True if the step's output was produced with settings other than its current ones."""
        from heimgeist.steps import STEPS_BY_ID

        d = self.output(step_id)
        cfg = self.configs.get(step_id)
        if d is None or cfg is None:
            return False
        meta = json.loads((d / "meta.json").read_text())
        return meta.get("config") != STEPS_BY_ID[step_id].run_signature(cfg, self)


@dataclass
class RunContext:
    """Everything a running step may use. ``out_dir`` is empty and becomes the step's output on success."""

    ctx: StepContext
    out_dir: Path
    cache_dir: Path
    progress: Progress

    def input_dir(self, step_id: str) -> Path:
        """Output folder of an earlier step."""
        return self.out_dir.parent / step_id


class StepNotReady(Exception):
    """Raised by run() when an earlier step's output is missing; shown to the user."""


class Step:
    id: ClassVar[str]
    title: ClassVar[str]
    summary: ClassVar[str]
    milestone: ClassVar[str]
    Config: ClassVar[type[StepConfig] | None] = None
    tasks: ClassVar[tuple[str, ...] | None] = None  # None: applies to every task
    kinds: ClassVar[tuple[str, ...] | None] = None  # project kinds (scratch, finetune); None: every kind
    runnable: ClassVar[bool] = False
    run_label: ClassVar[str] = "Run"
    rerun_label: ClassVar[str | None] = None  # the button once results exist; None: run_label + " again"
    # When the results no longer match: "<what> changed since <stale_since>." and what to do about it.
    stale_since: ClassVar[str] = "this was produced"
    stale_hint: ClassVar[str] = "Run it again to bring the results up to date."
    stale_warns: ClassVar[bool] = True  # False: a change is routine (training again), shown without a warning
    # True: the step page manages only the inputs; its results are a summary page among its files
    # (artifacts/<id>/summary, listed once its summary_file exists).
    summary_page: ClassVar[bool] = False
    summary_file: ClassVar[str] = "stats.json"  # the output file the summary page is made from
    monitored: ClassVar[bool] = False  # results and live progress are shown in the Training Monitor
    cancel_label: ClassVar[str] = "Cancel"  # e.g. "Stop" when stopping keeps what was done so far
    query_needs_output: ClassVar[bool] = True  # False: queries read only the outputs of earlier steps

    @property
    def implemented(self) -> bool:
        return self.Config is not None

    def applies_to(self, task: str) -> bool:
        return self.tasks is None or task in self.tasks

    def applies(self, project: Project) -> bool:
        return self.applies_to(project.task.type) and (self.kinds is None or project.kind in self.kinds)

    def defaults_for(self, task: str) -> dict[str, Any]:
        """Task-dependent default values (e.g. a chronological split for sensor data)."""
        return {}

    def default_config(self, task: str | None = None) -> StepConfig | None:
        if not self.Config:
            return None
        return self.Config.model_validate(self.defaults_for(task) if task else {})

    def substeps(self, task: str) -> list[Substep]:
        """Parts of this step that open one after another. Empty: the step is a single page."""
        return []

    def substep_blocked(self, substep_id: str, cfg: Any, ctx: StepContext) -> str | None:
        """A reason the user cannot continue past this substep yet, beyond its error findings."""
        return None

    def reading(self, cfg: Any, ctx: StepContext) -> Any:
        """Work in the background that the page waits for, e.g. large files being read: an object with
        ``message`` and ``progress`` (0-1 or None), or None. While it is set, the page asks again shortly."""
        return None

    def substep_states(self, cfg: Any, ctx: StepContext, findings: list[Finding]) -> list[SubstepState]:
        subs = [s for s in self.substeps(ctx.project.task.type) if not s.kinds or ctx.project.kind in s.kinds]
        if not subs or self.Config is None:
            return []
        task = ctx.project.task.type
        props = self.Config.model_json_schema()["properties"]
        owner: dict[str, str] = {}
        fields: dict[str, list[str]] = {s.id: [] for s in subs}
        for name, schema in props.items():
            tasks = schema.get("x-tasks")
            if tasks and task not in tasks:
                continue
            kinds = schema.get("x-kinds")
            if kinds and ctx.project.kind not in kinds:
                continue
            for sub in subs:
                if schema.get("x-group") in sub.groups:
                    fields[sub.id].append(name)
                    owner[name] = sub.id
        final = next((s.id for s in subs if s.final), subs[-1].id)
        counts: dict[str, dict[str, int]] = {s.id: {"error": 0, "warning": 0} for s in subs}
        order = {s.id: i for i, s in enumerate(subs)}
        for f in findings:
            # A finding about fields of several parts belongs to the last of them: blocking an earlier part
            # would grey out a field the user may need to change to resolve it.
            owners = [owner[p] for p in f.params if p in owner]
            target = max(owners, key=order.__getitem__) if owners else final
            if f.level in ("error", "warning"):
                counts[target][f.level] += 1
        states = []
        for sub in subs:
            blocked = self.substep_blocked(sub.id, cfg, ctx)
            if blocked is None and counts[sub.id]["error"]:
                blocked = "Resolve the problems marked in red first."
            states.append(
                SubstepState(
                    id=sub.id,
                    title=sub.title,
                    summary=sub.summary,
                    help=sub.help,
                    fields=fields[sub.id],
                    final=sub.final,
                    errors=counts[sub.id]["error"],
                    warnings=counts[sub.id]["warning"],
                    blocked=blocked,
                )
            )
        return states

    def options(self, cfg: Any, ctx: StepContext) -> dict[str, list[Option]]:
        """Choices that depend on the data, keyed by field name."""
        return {}

    def disabled(self, cfg: Any, ctx: StepContext) -> dict[str, str]:
        """Fields shown greyed out because the current choices make them unused, with the reason, keyed by
        field name. Their values are kept."""
        return {}

    def hidden(self, cfg: Any, ctx: StepContext) -> list[str]:
        """Fields not shown for this run, because there is nothing to choose (their values are kept)."""
        return []

    def guide(self, cfg: Any, ctx: StepContext) -> list[Panel]:
        """Panels shown with the settings, before running (format help, data preview, ...)."""
        return []

    def check(self, cfg: Any, ctx: StepContext) -> list[Finding]:
        return []

    def recommend(self, cfg: Any, ctx: StepContext) -> list[Recommendation]:
        return []

    def derive(self, cfg: Any, ctx: StepContext) -> list[Metric]:
        return []

    def run_signature(self, cfg: Any, ctx: StepContext) -> Any:
        """The settings an output depends on: when they change, the output is out of date. By default the
        step's own config; a step whose output also depends on another step's settings adds them."""
        return cfg.model_dump(mode="json")

    def run(self, cfg: Any, rc: RunContext) -> None:
        raise NotImplementedError

    def report(self, cfg: Any, out_dir: Path, ctx: StepContext) -> list[Panel]:
        return []

    def query(self, name: str, params: dict[str, str], out_dir: Path) -> Any:
        raise KeyError(name)

    def stream(self, name: str, params: dict[str, str], artifacts_dir: Path) -> Iterator[dict[str, Any]]:
        """Results that arrive bit by bit (e.g. generated text), from the outputs of earlier steps."""
        raise KeyError(name)

    def action(self, name: str, params: dict[str, Any], out_dir: Path) -> Any:
        """Something the user asks the step to do with its output (e.g. save a copy)."""
        raise KeyError(name)

    def downloads(self, out_dir: Path) -> list[str]:
        """Files of the output the GUI may download."""
        return []

    def parse(self, raw: dict[str, Any]) -> tuple[StepConfig, list[Finding]]:
        """Validate raw values from the GUI.

        Invalid fields are reported as error findings and fall back to their
        defaults, so the rest of the form keeps working.
        """
        assert self.Config is not None
        try:
            return self.Config.model_validate(raw), []
        except ValidationError as exc:
            cfg = self.Config()
            findings: list[Finding] = []
            bad = {str(e["loc"][0]) for e in exc.errors() if e["loc"]}
            for e in exc.errors():
                name = str(e["loc"][0]) if e["loc"] else ""
                label = self._label(name)
                findings.append(Finding(level="error", message=f"{label}: {e['msg']}", params=[name]))
            for name, value in raw.items():
                if name in self.Config.model_fields and name not in bad:
                    with contextlib.suppress(ValidationError):
                        setattr(cfg, name, value)
            return cfg, findings

    def _label(self, name: str) -> str:
        assert self.Config is not None
        f = self.Config.model_fields.get(name)
        return (f.title if f and f.title else name) or "value"

    def recommendations_that_differ(self, cfg: Any, ctx: StepContext) -> list[Recommendation]:
        return [r for r in self.recommend(cfg, ctx) if getattr(cfg, r.param, None) != r.value]
