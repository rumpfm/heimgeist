"""Step 2 of a fine-tune project: take over a model trained before (its weights, tokenizer and design)."""

from __future__ import annotations

import json
import math
import re
import shutil
import tempfile
import zipfile
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import torch

from heimgeist.core import versions
from heimgeist.core.conversation import NO_MARKERS, is_conversation, supports
from heimgeist.core.data.splits import copy_sample, line_starts, sample_records, sample_texts
from heimgeist.core.evaluate import build_record_stream, score
from heimgeist.core.model.transformer import ModelConfig, Transformer, build_on_meta, count_parameters
from heimgeist.core.project import BASE_PHASES, PHASE_NAMES
from heimgeist.core.tokenizers.model import Tokenizer
from heimgeist.steps.architecture import read_texts
from heimgeist.steps.base import (
    Finding,
    Metric,
    Option,
    Panel,
    RunContext,
    Step,
    StepConfig,
    StepContext,
    StepNotReady,
    Substep,
    param,
)
from heimgeist.steps.model_source import BASE_INFO, MANIFEST, tokenizer_dir_at

ORIGINAL_SAMPLE = 2_000
ORIGINAL_BYTES = 100 << 20  # the base's own text kept for replay and forgetting checks; larger splits are sampled
STATS_CHARS = 20_000_000  # text counted per split; the counts of larger splits are scaled up from a sample
BASE_LOSS_TOKENS = 20_000
TOKENIZER_FILE = "tok.json"
SPLITS = ("train", "valid", "test")
LABELS = {"positional": {"rope": "RoPE", "alibi": "ALiBi", "learned": "Learned", "sinusoidal": "Sinusoidal"},
          "norm": {"rmsnorm": "RMSNorm", "layernorm": "LayerNorm"},
          "activation": {"swiglu": "SwiGLU", "gelu": "GELU", "relu": "ReLU"}}

PROJECT, PACKAGE = {"source": ["project"]}, {"source": ["package"]}


class BaseModelConfig(StepConfig):
    source: Literal["project", "package"] = param(
        "project",
        label="Start from",
        help="A model trained in another Heimgeist project on this computer, or a package exported from "
        "Heimgeist (Export… in the project's menu).",
        group="Base",
        widget="cards",
    )
    project: str = param(
        "",
        label="Project",
        help="Projects with a trained model. The model is copied into this project, so later changes to that "
        "project do not affect this one.",
        group="Base",
        visible_if=PROJECT,
        widget="cards",
    )
    version: str = param(
        "",
        label="Version",
        help="Every training run of a project is saved as a version; a long run also keeps snapshots "
        "from its epochs. Start from the project's current model, or from any earlier version.",
        group="Base",
        visible_if=PROJECT,
        widget="cards",
    )
    package: list[str] = param(
        [],
        label="Package",
        help="Upload a .zip package exported from Heimgeist and tick it.",
        group="Base",
        visible_if=PACKAGE,
        widget="files",
        accept=".zip",
    )


# ==== finding base models ===========================================================================


def trained_model(artifacts: Path) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """(training.json, meta.json) of a project's trained model, if it has one."""
    t = artifacts / "training"
    if not ((t / "model.pt").is_file() and (t / "training.json").is_file() and (t / "meta.json").is_file()):
        return None
    return json.loads((t / "training.json").read_text()), json.loads((t / "meta.json").read_text())


@lru_cache(maxsize=64)
def _n_params(config_json: str) -> int:
    return count_parameters(build_on_meta(ModelConfig(**json.loads(config_json))))


def base_candidates(ctx: StepContext) -> list[dict[str, Any]]:
    """Other projects on this computer that have a trained model, or saved versions of one."""
    root = ctx.projects_root
    if root is None:
        return []
    out = []
    for pj in sorted(root.glob("*/project.json")):
        if pj.parent.name == ctx.project.id:
            continue
        project = json.loads(pj.read_text())
        if not _may_start_from(ctx, project):
            continue
        found = trained_model(pj.parent / "artifacts")
        saved = versions.listing(pj.parent)
        if found is None and not saved:
            continue
        if found is not None:
            training, meta = found
            trained_at = meta["finished_at"]
        else:  # the trained model was discarded, but its versions are kept
            training = json.loads((versions.version_dir(pj.parent, saved[0]["id"]) / "training.json").read_text())
            trained_at = saved[0].get("trained_at") or saved[0]["created_at"]
        evals = training["history"]["evals"]
        out.append({
            "id": project["id"], "name": project["name"], "kind": project.get("kind", "scratch"),
            "phase": project.get("phase"),
            "trained_at": trained_at, "params": _n_params(json.dumps(training["model_config"])),
            "tokens_seen": training["history"]["tokens_seen"],
            "valid_loss": evals[-1]["valid"] if evals else None,
            "current": found is not None, "versions": saved,
        })
    return sorted(out, key=lambda c: c["trained_at"], reverse=True)


def _may_start_from(ctx: StepContext, project: dict[str, Any]) -> bool:
    """A run of a project starts from checkpoints of the same project, of a phase it may follow."""
    run = ctx.project
    if not run.umbrella or not run.phase:
        return True
    return project.get("umbrella") == run.umbrella and project.get("phase") in BASE_PHASES[run.phase]


def _untrained_run(ctx: StepContext, project_id: str) -> str | None:
    """The name of a run of the same project that this run starts from but that has no model yet."""
    root = ctx.projects_root
    f = root / project_id / "project.json" if root and re.fullmatch(r"[a-z0-9-]+", project_id) else None
    if f is None or not f.is_file():
        return None
    project = json.loads(f.read_text())
    return project["name"] if _may_start_from(ctx, project) and ctx.project.umbrella else None


def version_value(project_id: str, vid: str) -> str:
    """How a version is chosen: with its project, as every project numbers its versions from 1."""
    return f"{project_id}:{vid}"


def chosen_version(cfg: BaseModelConfig) -> str:
    """The version id chosen for the chosen project; "" for its current model or a version of another project."""
    pid, _, vid = cfg.version.partition(":")
    return vid if pid == cfg.project else ""


def version_option(project_id: str, v: dict[str, Any]) -> Option:
    """A saved version as a choice: what it is, and how well it did."""
    res = v.get("results") or {}
    parts = [versions.describe(v)]
    if v.get("valid_loss") is not None:
        parts.append(f"validation loss {v['valid_loss']:.3f}")
    if res.get("bits_per_char") is not None:
        parts.append(f"{res['bits_per_char']:.3f} bits per character")
    parts.append(f"saved {v['created_at'][:16].replace('T', ' ')}")
    name = f"v{v['number']}" + (f" · {v['name']}" if v.get("name") else "")
    return Option(value=version_value(project_id, v["id"]), label=name,
                  hint="current" if v.get("current") else None, description=" · ".join(parts))


def fixed_start(cfg: BaseModelConfig, ctx: StepContext) -> bool:
    """Whether the run was created from a checkpoint of its project (annealing and SFT runs always are)."""
    run = ctx.project
    return bool(run.umbrella and run.phase in ("annealing", "sft") and cfg.source == "project" and cfg.project)


def start_point(cfg: BaseModelConfig, ctx: StepContext) -> dict[str, Any]:
    """The checkpoint a run starts from, as the "Starts from" card shows it."""
    root = ctx.projects_root
    f = root / cfg.project / "project.json" if root and re.fullmatch(r"[a-z0-9-]+", cfg.project) else None
    project = json.loads(f.read_text()) if f and f.is_file() else None
    out: dict[str, Any] = {"run": cfg.project, "umbrella": ctx.project.umbrella,
                           "run_name": project["name"] if project else None,
                           "phase": project.get("phase") if project else None,
                           "phase_name": PHASE_NAMES.get((project or {}).get("phase") or "", ""),
                           "exists": project is not None, "trained": False}
    c = next((c for c in base_candidates(ctx) if c["id"] == cfg.project), None)
    if c is None:
        return out
    vid = chosen_version(cfg)
    entry = next((v for v in c["versions"] if v["id"] == vid), None) if vid else \
        next((v for v in c["versions"] if v.get("current")), None)
    out.update(trained=bool(entry) or c["current"], params=c["params"], current_model=not vid)
    if entry:
        out.update(version=entry["id"], number=entry["number"], label=versions.label(entry),
                   description=versions.describe(entry), tokens_seen=entry.get("tokens_seen"),
                   valid_loss=entry.get("valid_loss"), trained_at=entry.get("trained_at") or entry["created_at"])
    else:  # its current model was never saved as a version
        out.update(tokens_seen=c["tokens_seen"], valid_loss=c["valid_loss"], trained_at=c["trained_at"])
    return out


def _zips(ctx: StepContext) -> list[str]:
    d = ctx.uploads_dir
    return sorted(f.name for f in d.iterdir() if f.suffix.lower() == ".zip") if d and d.is_dir() else []


# ==== the step ======================================================================================


class BaseModelStep(Step):
    id = "base"
    title = "Base model"
    milestone = "M7"
    kinds = ("finetune",)
    summary = (
        "Fine-tuning starts from a model that has already learned. Its tokenizer and design come with it and stay "
        "fixed; only its weights keep learning from your new text."
    )
    Config = BaseModelConfig
    runnable = True
    run_label = "Take over base model"

    def substeps(self, task: str) -> list[Substep]:
        return [
            Substep(id="choose", title="Starts from",
                    summary="The trained model this run continues from.", groups=["Base"]),
            Substep(id="take", title="Take over & check",
                    summary="Copy the base into this project and see how well its tokenizer handles your new text.",
                    final=True),
        ]

    def substep_blocked(self, substep_id: str, cfg: BaseModelConfig, ctx: StepContext) -> str | None:
        if substep_id == "choose" and (ctx.output("data") is None or ctx.output_outdated("data")):
            return "Prepare the dataset in step 1 first: the base model is checked against it."
        return None

    def hidden(self, cfg: BaseModelConfig, ctx: StepContext) -> list[str]:
        """A run of a project starts from the checkpoint it was created from: nothing to choose."""
        return list(BaseModelConfig.model_fields) if fixed_start(cfg, ctx) else []

    def guide(self, cfg: BaseModelConfig, ctx: StepContext) -> list[Panel]:
        if not fixed_start(cfg, ctx):
            return []
        return [Panel(type="start_from", title="Starts from", substep="choose", data=start_point(cfg, ctx))]

    def options(self, cfg: BaseModelConfig, ctx: StepContext) -> dict[str, list[Option]]:
        projects = [
            Option(value=c["id"], label=c["name"],
                   hint=PHASE_NAMES.get(c["phase"] or "") or ("fine-tuned" if c["kind"] == "finetune" else None),
                   description=f"{c['params']:,} parameters · read {c['tokens_seen']:,} tokens"
                   + (f" · validation loss {c['valid_loss']:.3f}" if c["valid_loss"] is not None else "")
                   + f" · trained {c['trained_at'][:10]}")
            for c in base_candidates(ctx)
        ]
        return {
            "source": [
                Option(value="project", label="A project on this computer",
                       description="Pick any project with a trained model, including fine-tuned ones."),
                Option(value="package", label="An exported package",
                       description="A .zip made with Export…, e.g. from another computer. Packages do not "
                       "contain training text, so forgetting cannot be measured."),
            ],
            "project": projects,
            "version": self._version_options(cfg, ctx),
            "package": [Option(value=z, label=z) for z in _zips(ctx)],
        }

    @staticmethod
    def _version_options(cfg: BaseModelConfig, ctx: StepContext) -> list[Option]:
        c = next((c for c in base_candidates(ctx) if c["id"] == cfg.project), None)
        if c is None:
            return []
        current = [Option(value="", label="Its current model", description="The model the project has now; if "
                          "it trains again, take it over again to use the new one.")] if c["current"] else []
        return current + [version_option(c["id"], v) for v in c["versions"]]

    def check(self, cfg: BaseModelConfig, ctx: StepContext) -> list[Finding]:
        out: list[Finding] = []
        if ctx.output("data") is None:
            out.append(Finding(level="error", message="Prepare the dataset in step 1 first."))
        if cfg.source == "project":
            ids = {c["id"]: c for c in base_candidates(ctx)}
            if not cfg.project:
                out.append(Finding(level="error", params=["project"], message="Choose the model to start from."
                                   if ids else "No other project has a trained model yet. Train one, or start "
                                   "from an exported package."))
            elif cfg.project not in ids:
                planned = _untrained_run(ctx, cfg.project)
                out.append(Finding(level="error", params=["project"], fix=None if planned else {"project": ""},
                                   message=f"This run starts from the model of “{planned}”, which is not trained "
                                   "yet. Train that run first." if planned else
                                   "This project no longer exists or has no trained model."))
            elif cfg.version and not chosen_version(cfg):
                out.append(Finding(level="error", params=["version"], fix={"version": ""},
                                   message="The version chosen belongs to another project. Choose one of this "
                                   "project's versions."))
            elif cfg.version and chosen_version(cfg) not in {v["id"] for v in ids[cfg.project]["versions"]}:
                out.append(Finding(level="error", params=["version"], fix={"version": ""},
                                   message="This version no longer exists. Choose another one."))
            elif not cfg.version and not ids[cfg.project]["current"]:
                out.append(Finding(level="error", params=["version"],
                                   message="This project has no current model, only saved versions. Choose one."))
            elif not cfg.version:
                info = _base_info(ctx)
                if info and info.get("project_id") == cfg.project and ids[cfg.project]["trained_at"] != \
                        info.get("trained_at"):
                    out.append(Finding(level="info", message=f"“{ids[cfg.project]['name']}” has a newer model "
                                       "than the one taken over. Take it over again to use it."))
        else:
            ticked = [z for z in cfg.package if z in _zips(ctx)]
            if len(ticked) != 1:
                out.append(Finding(level="error", params=["package"],
                                   message="Tick exactly one package (.zip)." if ticked or _zips(ctx)
                                   else "Upload a package (.zip) exported from Heimgeist."))
        stats = _stats(ctx)
        if stats:
            cov = stats["coverage"]
            if cov["unk_rate"] > 0.005:
                chars = "".join(c for c, _ in cov["unknown_chars"][:12])
                out.append(Finding(level="warning", message=f"{cov['unk_rate']:.1%} of your new text becomes "
                                   f"<unk>: the base tokenizer has never seen some of its characters ({chars}). "
                                   "A base model's vocabulary is fixed, so the model cannot learn them."))
            ratio = cov.get("tokens_per_word_ratio")
            if ratio and ratio > 1.5:
                out.append(Finding(level="warning", message=f"The base tokenizer cuts your new text into "
                                   f"{ratio:.1f}× as many pieces per word as its own training text. The new text "
                                   "is far from what the base learned; fine-tuning helps less."))
        return out

    def derive(self, cfg: BaseModelConfig, ctx: StepContext) -> list[Metric]:
        if cfg.source == "project":
            c = next((c for c in base_candidates(ctx) if c["id"] == cfg.project), None)
            if c:
                return [Metric(key="params", label="Parameters", value=c["params"])]
        return []

    def run_signature(self, cfg: BaseModelConfig, ctx: StepContext) -> Any:
        d = cfg.model_dump(mode="json")
        return {"source": d["source"], "project": d["project"] if cfg.source == "project" else None,
                "version": chosen_version(cfg) or None if cfg.source == "project" else None,
                "package": d["package"] if cfg.source == "package" else None}

    # ---- taking over ----------------------------------------------------------------------------------

    def run(self, cfg: BaseModelConfig, rc: RunContext) -> None:
        p, out = rc.progress, rc.out_dir
        data_dir = rc.input_dir("data")
        if not (data_dir / "train.jsonl").is_file():
            raise StepNotReady("Prepare the dataset in step 1 first.")
        p(0.05, "Copying the base model…")
        if cfg.source == "project":
            info = _take_from_project(rc.ctx, cfg.project, out, chosen_version(cfg))
        else:
            ticked = [z for z in cfg.package if rc.ctx.uploads_dir and (rc.ctx.uploads_dir / z).is_file()]
            if len(ticked) != 1:
                raise StepNotReady("Tick exactly one package (.zip).")
            assert rc.ctx.uploads_dir is not None
            info = _take_from_package(rc.ctx.uploads_dir / ticked[0], out)

        tok = Tokenizer.load(out / TOKENIZER_FILE)
        mc = ModelConfig(**info["model_config"])
        if tok.size != mc.vocab_size:
            raise ValueError(f"The tokenizer has {tok.size} tokens but the model expects {mc.vocab_size}.")
        model = Transformer(mc)
        try:
            model.load_state_dict(torch.load(out / "model.pt", weights_only=True))
        except RuntimeError as exc:
            raise ValueError(f"The weights do not fit the model's design: {exc}") from None
        model.eval()
        (out / MANIFEST).write_text(json.dumps({
            "algorithm": tok.algorithm,
            "tokenizers": {"shared": {"file": TOKENIZER_FILE, "label": "Shared", "fields": ["text"],
                                      "vocab_size": tok.size}},
            "field_tokenizer": {"text": "shared"},
            "specials": tok.specials,
        }, indent=2, ensure_ascii=False))

        p(0.35, "Running your new text through the base tokenizer…")
        texts = {s: sample_texts(data_dir / f"{s}.jsonl", max_chars=STATS_CHARS) for s in SPLITS}
        per_split = {s: _scaled(_split_stats(tok, t), data_dir / f"{s}.jsonl") for s, t in texts.items()}
        coverage = _coverage(tok, texts["train"], per_split["train"])
        original = out / "original" / "train.jsonl"
        if original.is_file():
            orig = _split_stats(tok, read_texts(original, ORIGINAL_SAMPLE))
            if orig["words"] and per_split["train"]["words"]:
                coverage["original_tokens_per_word"] = orig["tokens"] / orig["words"]
                coverage["tokens_per_word_ratio"] = coverage["tokens_per_word"] / coverage["original_tokens_per_word"]

        p(0.7, "Measuring the base model on your new text…")
        ref_split = "valid" if texts["valid"] else "train"
        ref = sample_records(data_dir / f"{ref_split}.jsonl", max_chars=STATS_CHARS)
        conversation = bool(ref) and is_conversation(ref[0])
        if conversation and not supports(tok):
            raise StepNotReady(NO_MARKERS)
        seq_len = int((info.get("train_config") or {}).get("seq_len", mc.max_seq_len))
        # Measured as fine-tuning will measure it: for questions and answers, on the answers only.
        ids, mask, chars, _ = build_record_stream(ref, tok, BASE_LOSS_TOKENS)
        s = score(model, ids, chars, min(seq_len, mc.max_seq_len), mask=mask if conversation else None)
        info.update({
            "new_valid_loss": s.loss, "new_valid_bits_per_char": s.bits_per_char,
            "new_valid_split": ref_split,
            "n_params": count_parameters(model), "uniform_loss": math.log(mc.vocab_size),
        })
        (out / "stats.json").write_text(json.dumps({
            "per_field": {"text": {s: per_split[s] for s in SPLITS}}, "coverage": coverage,
        }, ensure_ascii=False))
        (out / BASE_INFO).write_text(json.dumps(info, indent=2, ensure_ascii=False))

    def report(self, cfg: BaseModelConfig, out_dir: Path, ctx: StepContext) -> list[Panel]:
        f = out_dir / BASE_INFO
        if not f.is_file():
            return []
        info = json.loads(f.read_text())
        st = json.loads((out_dir / "stats.json").read_text())
        mc = info["model_config"]
        panels = [
            Panel(
                type="metrics",
                title=f"Base: {info['name']}",
                help="Before any fine-tuning, the base model scores this loss on the new text. "
                "Fine-tuning should bring it down.",
                data={"items": [
                    {"label": "Parameters", "value": info["n_params"]},
                    {"label": "Vocabulary", "value": mc["vocab_size"]},
                    {"label": "Context length", "value": mc["max_seq_len"]},
                    {"label": "Loss on your new text", "value": round(info["new_valid_loss"], 3)},
                    {"label": "Loss of uniform guessing", "value": round(info["uniform_loss"], 3)},
                ]},
            ),
            Panel(
                type="table",
                title="Taken over and fixed",
                help="Fine-tuning changes the weights only. Everything below comes with the base model.",
                data={"columns": [{"key": "setting", "label": "Setting", "numeric": False},
                                  {"key": "value", "label": "Value", "numeric": False}],
                      "rows": _design_rows(info)},
            ),
            Panel(
                type="table",
                title="Your new text through the base tokenizer",
                help="Token counts per split, how many words become how many tokens, and how much becomes <unk> "
                "(a token for anything the tokenizer cannot represent).",
                data={
                    "columns": [{"key": "split", "label": "Split", "numeric": False},
                                {"key": "texts", "label": "Texts", "numeric": True},
                                {"key": "tokens", "label": "Tokens", "numeric": True},
                                {"key": "per_word", "label": "Tokens per word", "numeric": True},
                                {"key": "unk", "label": "Unknown", "numeric": False}],
                    "rows": [
                        {"split": {"train": "Training", "valid": "Validation", "test": "Test"}[s],
                         "texts": v["texts"], "tokens": v["tokens"],
                         "per_word": round(v["tokens"] / v["words"], 2) if v["words"] else None,
                         "unk": f"{v['unk'] / v['tokens']:.2%}" if v["tokens"] else "–"}
                        for s, v in st["per_field"]["text"].items() if v["texts"]
                    ],
                },
            ),
        ]
        cov = st["coverage"]
        if cov.get("original_tokens_per_word"):
            panels.append(Panel(type="note", title="Compared with the base's own text", data={
                "text": f"The base tokenizer needs {cov['tokens_per_word']:.2f} tokens per word for your new text "
                f"and {cov['original_tokens_per_word']:.2f} for the text it was trained on. Close numbers mean the "
                "new text uses words and spellings the tokenizer knows."}))
        if cov["unknown_chars"]:
            listed = ", ".join(f"“{c}” ({n:,}×)" for c, n in cov["unknown_chars"][:20])
            panels.append(Panel(type="note", title="Characters the base tokenizer does not know",
                                data={"text": f"These become <unk> and cannot be learned: {listed}."}))
        if not info.get("has_original_text"):
            panels.append(Panel(type="note", title="Without the base's training text", data={
                "text": "Packages do not contain training text. Mixing original text into fine-tuning and measuring "
                "how much the model forgets are not available for this base."}))
        return panels


# ==== helpers =======================================================================================


def _base_info(ctx: StepContext) -> dict[str, Any] | None:
    d = ctx.output("base")
    f = d / BASE_INFO if d else None
    return json.loads(f.read_text()) if f and f.is_file() else None


def _stats(ctx: StepContext) -> dict[str, Any] | None:
    d = ctx.output("base")
    if d is None or ctx.output_outdated("base") or not (d / "stats.json").is_file():
        return None
    return json.loads((d / "stats.json").read_text())


def _take_from_project(ctx: StepContext, project_id: str, out: Path, version: str = "") -> dict[str, Any]:
    root = ctx.projects_root
    src = root / project_id if root else None
    if src is None or not (src / "project.json").is_file() or src.name == ctx.project.id:
        raise StepNotReady("Choose a project with a trained model.")
    artifacts = src / "artifacts"
    project = json.loads((src / "project.json").read_text())
    saved: dict[str, Any] | None = None
    if version:
        try:
            vdir = versions.version_dir(src, version)
        except versions.VersionNotFound:
            raise StepNotReady("That version no longer exists.") from None
        saved = versions.read(src, version)
        training = json.loads((vdir / "training.json").read_text())
        trained_at = saved.get("trained_at") or saved["created_at"]
        shutil.copyfile(vdir / "model.pt", out / "model.pt")
        tok_dir = vdir / versions.TOKENIZER_DIR
    else:
        found = trained_model(artifacts)
        if found is None:
            raise StepNotReady("That project has no trained model.")
        training, meta = found
        trained_at = meta["finished_at"]
        shutil.copyfile(artifacts / "training" / "model.pt", out / "model.pt")
        tok_dir = tokenizer_dir_at(artifacts)
    manifest = json.loads((tok_dir / MANIFEST).read_text())
    shutil.copyfile(tok_dir / next(iter(manifest["tokenizers"].values()))["file"], out / TOKENIZER_FILE)
    has_text = False
    for split in ("train", "valid"):
        f = artifacts / "data" / f"{split}.jsonl"
        if f.is_file():
            (out / "original").mkdir(exist_ok=True)
            copy_sample(f, out / "original" / f.name, ORIGINAL_BYTES)
            has_text = True
    scores = None
    ev = artifacts / "evaluation" / "evaluation.json"
    if saved is not None:
        res = saved.get("results") or {}
        if res.get("loss") is not None:
            scores = {"loss": res["loss"], "bits_per_char": res["bits_per_char"], "split": res["split"]}
    elif ev.is_file():
        e = json.loads(ev.read_text())
        scores = {"loss": e["loss"], "bits_per_char": e["bits_per_char"], "split": e["split"]}
    lineage = []
    base_info = artifacts / "base" / BASE_INFO
    if saved is not None:
        lineage = list(saved.get("lineage") or [])
    elif base_info.is_file():  # the base was itself fine-tuned
        b = json.loads(base_info.read_text())
        lineage = [b["name"], *b.get("lineage", [])]
    name = project["name"] if saved is None else f"{project['name']} · {versions.label(saved)}"
    return {
        "source": "project", "project_id": project_id, "version": version or versions.current_id(src), "name": name,
        "trained_at": trained_at,
        "model_config": training["model_config"], "train_config": training["train_config"],
        "training_tokens": training["history"]["tokens_seen"], "scores": scores,
        "has_original_text": has_text, "lineage": lineage,
    }


def _take_from_package(zip_path: Path, out: Path) -> dict[str, Any]:
    try:
        zf = zipfile.ZipFile(zip_path)
    except zipfile.BadZipFile:
        raise ValueError(f"{zip_path.name} is not a valid .zip file.") from None
    with zf, tempfile.TemporaryDirectory() as tmp:
        configs = [n for n in zf.namelist() if n.endswith("config.json") and n.count("/") <= 1]
        if not configs:
            raise ValueError(f"{zip_path.name} is not a Heimgeist package: config.json is missing.")
        top = configs[0].rsplit("/", 1)[0] + "/" if "/" in configs[0] else ""
        needed = [f"{top}config.json", f"{top}model.pt", f"{top}tokenizer.json"]
        for n in needed:
            if n not in zf.namelist():
                raise ValueError(f"{zip_path.name} is not a complete Heimgeist package: {n} is missing.")
            zf.extract(n, tmp)
        folder = Path(tmp) / top
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        if config.get("format") != "heimgeist-1":
            raise ValueError(f"{zip_path.name} was not exported by Heimgeist (unknown format).")
        state = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
        torch.save({k: v.float() if v.is_floating_point() else v for k, v in state.items()}, out / "model.pt")
        shutil.copyfile(folder / "tokenizer.json", out / TOKENIZER_FILE)
    lineage = [b for b in [(config.get("fine_tuned_from") or {}).get("name")] if b]
    return {
        "source": "package", "package": zip_path.name, "name": config.get("name", zip_path.stem),
        "trained_at": config.get("created"), "model_config": config["model"], "train_config": None,
        "training_tokens": (config.get("training") or {}).get("tokens_seen"), "scores": config.get("evaluation"),
        "has_original_text": False, "lineage": lineage,
    }


def _split_stats(tok: Tokenizer, texts: list[str]) -> dict[str, int]:
    tokens = unk = words = chars = 0
    for t in texts:
        ids = tok.encode(t)
        tokens += len(ids) + 1  # + end of text
        unk += sum(i == tok.unk_id for i in ids)
        words += len(t.split())
        chars += len(t) + 1
    return {"texts": len(texts), "tokens": tokens, "unk": unk, "words": words, "chars": chars}


def _scaled(stats: dict[str, int], path: Path) -> dict[str, int]:
    """Counts of a sample scaled up to the whole split."""
    n = len(line_starts(path)) if stats["texts"] else 0
    if n <= stats["texts"]:
        return stats
    f = n / stats["texts"]
    return {**{k: round(v * f) for k, v in stats.items()}, "texts": n}


def _coverage(tok: Tokenizer, texts: list[str], train: dict[str, int]) -> dict[str, Any]:
    counts = Counter(c for t in texts for c in t if not c.isspace())
    unknown = [(c, n) for c, n in counts.most_common() if tok.unk_id in tok.encode(c)]
    return {
        "unk_rate": train["unk"] / train["tokens"] if train["tokens"] else 0.0,
        "unknown_chars": unknown[:50],
        "tokens_per_word": train["tokens"] / train["words"] if train["words"] else 0.0,
    }


def _design_rows(info: dict[str, Any]) -> list[dict[str, str]]:
    mc = info["model_config"]
    origin = (f"Project “{info['name']}”" if info["source"] == "project" else f"Package {info['package']}")
    if info.get("lineage"):
        origin += " (fine-tuned from " + " ← ".join(info["lineage"]) + ")"
    rows = [
        ("Taken from", origin),
        ("Trained", (info.get("trained_at") or "")[:16].replace("T", " ")),
        ("Vocabulary", f"{mc['vocab_size']:,} tokens"),
        ("Context length", f"{mc['max_seq_len']} tokens"),
        ("Size", f"{mc['n_layers']} layers × {mc['n_heads']} heads, {mc['d_model']} numbers per token, "
                 f"feed-forward {mc['d_ff']}"),
        ("Positions", LABELS["positional"][mc["positional"]]),
        ("Normalisation", f"{LABELS['norm'][mc['norm']]}, {'pre' if mc['norm_position'] == 'pre' else 'post'}-norm"),
        ("Activation", LABELS["activation"][mc["activation"]]),
        ("Weight tying", "on" if mc["tie_embeddings"] else "off"),
        ("Dropout", f"{mc['dropout']:g} (can be changed for fine-tuning)"),
    ]
    if info.get("scores"):
        s = info["scores"]
        rows.append(("Its score", f"loss {s['loss']:.3f} on its own {s.get('split', 'test')} text, "
                     f"{s['bits_per_char']:.3f} bits per character"))
    return [{"setting": a, "value": b} for a, b in rows]
