"""Step 5: train the model on the prepared text and watch it learn."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import torch

from heimgeist.core import hardware, versions
from heimgeist.core.conversation import NO_MARKERS, QUESTION, is_conversation, question_ids, supports
from heimgeist.core.lineage import data_available
from heimgeist.core.model.lora import apply_lora, freeze_lower, merge_lora
from heimgeist.core.model.transformer import ModelConfig, Transformer, build_on_meta
from heimgeist.core.progress import Cancelled
from heimgeist.core.tokenfile import TOKENS_DIR, encoded
from heimgeist.core.tokenfile import paths as token_paths
from heimgeist.core.tokenizers.model import EOS
from heimgeist.core.training import (
    History,
    TokenStream,
    TrainConfig,
    available_devices,
    lr_at,
    train,
)
from heimgeist.remote.bundle import build_model, make_sample, stream_of
from heimgeist.steps import model_source
from heimgeist.steps import training_help as text
from heimgeist.steps import training_remote as remote
from heimgeist.steps.architecture import REMOTE_PRECISION, first_records, load_tokenizer, tokenizer_file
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

SAMPLE_PROMPT_TOKENS = 8
SAMPLE_NEW_TOKENS = 60
SAMPLE_TEMPERATURE = 0.8
NUMERIC_AUTO = ("learning_rate", "min_lr_ratio", "warmup_steps", "weight_decay", "grad_clip", "eval_every",
                "freeze_layers", "lora_rank", "dropout", "accumulation")
EVAL_MINUTES = 30  # long runs are also measured at least this often
SHARED_MEMORY_SHARE = 0.5  # on a Mac, training may use this share of the memory without a warning
MIN_LR_AUTO = 0.1  # the schedule ends at this share of the peak learning rate, unless chosen
MAX_SNAPSHOTS = 10  # saved during one run, at most (each is a full copy of the model)
SNAPSHOT_MINUTES = 5.0  # of training between two snapshots: a run that is quick to repeat keeps only its result
BETA2_REF = 0.95, 524_288  # Adam's β2 for steps of this many tokens (GPT-2 / GPT-3 recipes); kept per token
BETA2_RANGE = 0.95, 0.999
CHECKPOINTS = ".checkpoints"  # in the project's outputs; survives a failed or interrupted run
DIRECT_LARGE = 500 << 20  # without a network volume, prepared text above this size is worth a warning
REMOTE_DIR = ".remote"  # in the project's outputs: the note of a run on a cloud GPU while its machine exists

OPTIMIZERS = {"adamw": "AdamW", "adam": "Adam", "sgd": "SGD with momentum"}
SCHEDULES = {"cosine": "Cosine decay", "linear": "Linear decay", "constant": "Constant"}
DEVICES = {"cpu": "CPU", "mps": "Apple GPU (MPS)", "cuda": "NVIDIA GPU (CUDA)", remote.REMOTE: remote.LABEL}
METHODS = {"full": "Full fine-tuning", "freeze": "Freeze the lower layers", "lora": "LoRA"}
FT = ("finetune",)


class TrainingConfig(StepConfig):
    steps: int = param(
        1000,
        label="Training steps",
        help=text.STEPS,
        group="Length",
        ge=1,
        le=1_000_000,
    )
    batch_size: int = param(
        16,
        label="Batch size",
        help=text.BATCH,
        group="Length",
        unit="sequences",
        ge=1,
        le=1024,
    )
    accumulation: int | None = param(
        None,
        label="Batches per step",
        help=text.ACCUMULATION,
        group="Length",
        unit="batches",
        advanced=True,
        ge=1,
        le=4096,
    )
    resume: bool = param(
        True,
        label="Continue from the last checkpoint",
        help=text.RESUME,
        group="Length",
        advanced=True,
    )
    keep_awake: bool = param(
        True,
        label="Keep the computer awake",
        help=text.KEEP_AWAKE,
        group="Length",
    )
    optimizer: Literal["auto", "adamw", "adam", "sgd"] = param(
        "auto",
        label="Optimiser",
        help=text.OPTIMIZER,
        group="Optimisation",
        advanced=True,
    )
    learning_rate: float | None = param(
        None,
        label="Learning rate",
        help=text.LEARNING_RATE,
        group="Optimisation",
        advanced=True,
        gt=0.0,
        le=10.0,
    )
    schedule: Literal["auto", "cosine", "linear", "constant"] = param(
        "auto",
        label="Learning-rate schedule",
        help=text.SCHEDULE,
        group="Optimisation",
        advanced=True,
    )
    min_lr_ratio: float | None = param(
        None,
        label="Decays to",
        help=text.MIN_LR,
        group="Optimisation",
        advanced=True,
        unit="× the peak",
        ge=0.0,
        le=1.0,
    )
    warmup_steps: int | None = param(
        None,
        label="Warm-up",
        help=text.WARMUP,
        group="Optimisation",
        advanced=True,
        unit="steps",
        ge=0,
    )
    weight_decay: float | None = param(
        None,
        label="Weight decay",
        help=text.WEIGHT_DECAY,
        group="Optimisation",
        advanced=True,
        ge=0.0,
        le=1.0,
    )
    grad_clip: float | None = param(
        None,
        label="Gradient clipping",
        help=text.GRAD_CLIP,
        group="Optimisation",
        advanced=True,
        gt=0.0,
        le=100.0,
    )
    eval_every: int | None = param(
        None,
        label="Measure every",
        help=text.EVAL_EVERY,
        group="Optimisation",
        advanced=True,
        unit="steps",
        ge=1,
    )
    checkpoint_minutes: int = param(
        30,
        label="Save a checkpoint every",
        help=text.CHECKPOINT_MINUTES,
        group="Optimisation",
        advanced=True,
        unit="minutes",
        ge=1,
        le=1440,
    )
    device: Literal["auto", "cpu", "mps", "cuda", "runpod"] = param(
        "auto",
        label="Hardware",
        help=text.DEVICE,
        group="Optimisation",
        advanced=True,
    )
    remote_gpu: str = param(
        "auto",
        label="Cloud GPU",
        help=text.REMOTE_GPU,
        group="Optimisation",
        advanced=True,
        visible_if={"device": ["runpod"]},
    )
    remote_hours: float = param(
        24.0,
        label="End the cloud machine after",
        help=text.REMOTE_HOURS,
        group="Optimisation",
        advanced=True,
        visible_if={"device": ["runpod"]},
        unit="hours",
        ge=0.25,
        le=720.0,
    )
    seed: int = param(
        0,
        label="Random seed",
        help=text.SEED,
        group="Optimisation",
        advanced=True,
        ge=0,
    )
    keep_best: bool = param(
        True,
        label="Keep the best",
        help=text.KEEP_BEST,
        group="Optimisation",
        advanced=True,
    )
    method: Literal["auto", "full", "freeze", "lora"] = param(
        "auto",
        label="Method",
        help=text.METHOD,
        group="Fine-tuning",
        kinds=FT,
        widget="cards",
    )
    freeze_layers: int | None = param(
        None,
        label="Frozen blocks",
        help=text.FREEZE_LAYERS,
        group="Fine-tuning",
        kinds=FT,
        visible_if={"method": ["freeze"]},
        ge=0,
        le=1000,
    )
    lora_rank: int | None = param(
        None,
        label="LoRA rank",
        help=text.LORA_RANK,
        group="Fine-tuning",
        kinds=FT,
        visible_if={"method": ["lora"]},
        ge=1,
        le=512,
    )
    lora_feed_forward: bool = param(
        True,
        label="Also adapt the feed-forward layers",
        help=text.LORA_FEED_FORWARD,
        group="Fine-tuning",
        kinds=FT,
        visible_if={"method": ["lora"]},
    )
    replay_fraction: float = param(
        0.0,
        label="Original text mixed in",
        help=text.REPLAY,
        group="Fine-tuning",
        kinds=FT,
        advanced=True,
        ge=0.0,
        le=0.9,
    )
    dropout: float | None = param(
        None,
        label="Dropout",
        help=text.DROPOUT_FT,
        group="Fine-tuning",
        kinds=FT,
        advanced=True,
        ge=0.0,
        le=0.8,
    )


# ==== automatic settings ============================================================================


@dataclass
class TrainChoice:
    field: str
    label: str
    shown: str
    auto: bool
    reason: str
    value: Any = None  # the concrete value


def adam_beta2(step_tokens: int) -> float:
    """β2 with the same half-life in tokens as the reference: β2' = β2^(tokens / reference tokens)."""
    b, ref = BETA2_REF
    low, high = BETA2_RANGE
    return float(f"{min(high, max(low, b ** (step_tokens / ref))):.4g}")


def auto_lr(d_model: int, optimizer: str) -> float:
    if optimizer == "sgd":
        return 0.05
    lr = 1e-3 * math.sqrt(256 / d_model)  # 1e-3 at d_model 256, ~6e-4 at 768 (GPT-2 small)
    return float(f"{min(lr, 2e-3):.2g}")


PRECISIONS = {"fp32": "32-bit (float32)", "bf16": "16-bit (bfloat16)", "fp16": "16-bit (float16)"}


def resolve(cfg: TrainingConfig, d_model: int, seq_len: int, base: dict[str, Any] | None = None,
            precision: str = "auto", phase: str | None = None) -> tuple[TrainConfig, list[TrainChoice]]:
    """Every automatic training setting made concrete. ``base``: the base model's info when fine-tuning."""
    choices: list[TrainChoice] = []

    def pick(field: str, label: str, auto_value: Any, reason: str, shown: dict[Any, str] | None = None) -> Any:
        raw = getattr(cfg, field)
        is_auto = raw in ("auto", None)
        value = auto_value if is_auto else raw
        text = (shown or {}).get(value, f"{value:g}" if isinstance(value, float) else str(value))
        choices.append(TrainChoice(field, label, text, is_auto, reason if is_auto else "Your choice.", value))
        return value

    optimizer = pick("optimizer", "Optimiser", "adamw",
                     "Adapts the step size for every weight and decays weights separately: the standard for "
                     "transformers (GPT-2 and later).", OPTIMIZERS)
    if base is not None:
        btc = base.get("train_config") or {}
        base_lr = btc.get("learning_rate")
        same_optimizer = btc.get("optimizer", "adamw") == optimizer
        peak = base_lr if base_lr and same_optimizer else auto_lr(d_model, optimizer)
        base_end = btc.get("min_lr_ratio", MIN_LR_AUTO) if btc.get("schedule", "cosine") != "constant" else 1.0
        lora = cfg.method == "lora"
        if lora:
            lr = pick("learning_rate", "Learning rate", float(f"{peak:.2g}"),
                      "The base's own peak rate: LoRA learns best at about 10 times the rate of full fine-tuning "
                      "(Schulman et al. 2025, “LoRA Without Regret”).")
        elif phase == "annealing" and base_lr and same_optimizer and base_end >= 0.02:
            lr = pick("learning_rate", "Learning rate", float(f"{base_lr * base_end:.2g}"),
                      f"Where the base's run ended ({base_end:.0%} of its peak {base_lr:g}): annealing carries on "
                      "the decay from there instead of raising the rate again.")
        else:
            lr = pick("learning_rate", "Learning rate", float(f"{peak / 10:.2g}"),
                      f"A tenth of the base's peak learning rate ({base_lr:g}): big steps would overwrite what the "
                      "base learned." if base_lr and same_optimizer else
                      "A tenth of the usual rate for this model width: big steps would overwrite what the base "
                      "learned.")
    else:
        lr = pick("learning_rate", "Learning rate", auto_lr(d_model, optimizer),
                  "SGD needs a much larger learning rate than Adam-type optimisers." if optimizer == "sgd" else
                  f"About 1e-3 × √(256 / d_model) for d_model {d_model}: wider models need smaller steps "
                  "(GPT-2 small, d_model 768, uses 6e-4).")
    if base is not None:
        schedule = pick("schedule", "Schedule", "linear",
                        "Falls evenly to the end. Ending a run with a straight decay to zero works better than a "
                        "cosine (Hägele et al. 2024; Bergsma et al. 2025).", SCHEDULES)
    else:
        schedule = pick("schedule", "Schedule", "cosine",
                        "Falls slowly at first and fast in the middle, then flattens out: the most common choice "
                        "for pre-training.", SCHEDULES)
    auto_floor = 0.0 if base is not None else MIN_LR_AUTO
    floor = auto_floor if cfg.min_lr_ratio is None else cfg.min_lr_ratio
    min_lr_ratio = pick("min_lr_ratio", "Decays to", auto_floor,
                        "Zero: annealing lets the rate fall to nothing, so the model settles into this text."
                        if phase == "annealing" else
                        "Zero: the last steps settle the model into the new text. Decaying to zero ends better "
                        "than stopping at a tenth (Bergsma et al. 2025)." if base is not None else
                        "A tenth of the peak: an annealing run can take it on to zero. Without one, 0% ends a "
                        "little better (Bergsma et al. 2025).", {floor: f"{floor:.0%} of the peak"})
    if base is not None:
        warmup = pick("warmup_steps", "Warm-up", max(10, min(100, round(cfg.steps * 0.05))) if cfg.steps > 20
                      else 0, "Short (5% of the steps, at most 100): the weights are already trained, the optimiser "
                      "only needs to collect gradient statistics.")
    else:
        warmup = pick("warmup_steps", "Warm-up",
                      max(10, min(500, round(cfg.steps * 0.05))) if cfg.steps > 20 else 0,
                      "5% of the steps (at least 10, at most 500): enough for the optimiser to collect gradient "
                      "statistics before taking full-size steps.")
    wd = pick("weight_decay", "Weight decay", 0.1 if optimizer == "adamw" else 0.0,
              "0.1 on weight matrices, the usual value for AdamW (not on norms and biases)." if optimizer == "adamw"
              else "Only AdamW applies weight decay separately from the gradient; with this optimiser it is off.")
    clip = pick("grad_clip", "Gradient clipping", 1.0,
                "Gradients longer than 1.0 are shortened: a cheap safeguard used by almost every language model.")
    eval_every = pick("eval_every", "Measure every", max(1, cfg.steps // 10),
                      f"Ten measurements per run, and at least one every {EVAL_MINUTES} minutes: enough for a "
                      "curve, cheap enough not to slow training down.")
    accumulation = pick("accumulation", "Batches per step", 1,
                        "One batch per step: on one machine, more, smaller steps learn at least as much per token "
                        "as gathering batches into one step (Marek et al. 2025). Adam's β2 is adjusted to the "
                        "step size instead.")
    devices = available_devices()
    device = pick("device", "Hardware", devices[0],
                  f"The fastest hardware found on this computer ({', '.join(DEVICES[d] for d in devices)}).",
                  DEVICES)
    cloud = device == remote.REMOTE
    if cloud:
        device = "cuda"  # what the worker trains on
    elif device not in devices:  # e.g. a project made on another computer: the check reports it
        device = devices[0]
        choices[-1] = TrainChoice("device", "Hardware", DEVICES[device], True,
                                  "The chosen hardware is not on this computer, so the fastest one found is used.")
    automatic = precision == "auto"
    if automatic and cloud:
        precision, why = "bf16", REMOTE_PRECISION
    elif automatic:
        precision, why = hardware.auto_precision(device)
    else:
        why = "Set in the Architecture step's expert settings."
    if not cloud and not hardware.supports(device, precision):
        precision, why = "fp32", "The chosen 16-bit format does not train on this hardware, so 32-bit is used."
    choices.append(TrainChoice("precision", "Training precision", PRECISIONS[precision], automatic, why))
    step_tokens = cfg.batch_size * seq_len * accumulation
    beta2 = adam_beta2(step_tokens)
    if optimizer != "sgd":
        choices.append(TrainChoice(
            "beta2", "Adam β2", f"{beta2:g}", True,
            f"How long Adam remembers past gradients, kept the same in tokens as β2 = {BETA2_REF[0]} with steps of "
            f"{BETA2_REF[1]:,} tokens (Marek et al. 2025): steps of {step_tokens:,} tokens need a longer memory "
            f"(within {BETA2_RANGE[0]}–{BETA2_RANGE[1]}).", beta2))
    tc = TrainConfig(
        beta2=beta2,
        precision=precision,  # type: ignore[arg-type]
        steps=cfg.steps, batch_size=cfg.batch_size, seq_len=seq_len, optimizer=optimizer, learning_rate=lr,
        warmup_steps=min(warmup, cfg.steps), schedule=schedule, min_lr_ratio=min_lr_ratio, weight_decay=wd,
        grad_clip=clip, eval_every=eval_every, device=device, seed=cfg.seed, keep_best=cfg.keep_best,
        replay_fraction=cfg.replay_fraction if base is not None else 0.0,
        accumulation=accumulation, eval_minutes=EVAL_MINUTES, checkpoint_minutes=cfg.checkpoint_minutes,
    )
    return tc, choices


@dataclass
class FineTune:
    method: str
    freeze_layers: int
    lora_rank: int
    lora_feed_forward: bool
    replay_fraction: float
    dropout: float


def resolve_finetune(cfg: TrainingConfig, base: dict[str, Any]) -> tuple[FineTune, list[TrainChoice]]:
    mc = base["model_config"]
    choices: list[TrainChoice] = []

    def pick(field: str, label: str, auto_value: Any, reason: str, shown: dict[Any, str] | None = None) -> Any:
        raw = getattr(cfg, field)
        is_auto = raw in ("auto", None)
        value = auto_value if is_auto else raw
        text = (shown or {}).get(value, f"{value:g}" if isinstance(value, float) else str(value))
        choices.append(TrainChoice(field, label, text, is_auto, reason if is_auto else "Your choice."))
        return value

    method = pick("method", "Method", "full", "The models built here are small: updating every weight gives the "
                  "best result and still trains quickly.", METHODS)
    freeze = lora_rank = 0
    if method == "freeze":
        freeze = pick("freeze_layers", "Frozen blocks", max(1, mc["n_layers"] // 2),
                      f"The lower half of the {mc['n_layers']} blocks: lower layers learn general patterns (spelling, "
                      "common words) that carry over; upper layers adapt to the new text.")
    if method == "lora":
        lora_rank = pick("lora_rank", "LoRA rank", max(1, min(8, mc["d_model"] // 8)),
                         "8, the usual starting point from the LoRA paper (at most an eighth of d_model): enough "
                         "to learn a change of style, with very few trainable numbers.")
    dropout = pick("dropout", "Dropout", float(mc["dropout"]), "The base model's value.")
    choices.append(TrainChoice("replay_fraction", "Original text mixed in", f"{cfg.replay_fraction:.0%}",
                               cfg.replay_fraction == 0.0,
                               "None: trains on your new text only. Mix some in if the model should keep what "
                               "the base knew." if cfg.replay_fraction == 0.0 else "Your choice."))
    return FineTune(method, freeze, lora_rank, cfg.lora_feed_forward, cfg.replay_fraction, dropout), choices


def trainable_parameters(mc: ModelConfig, ft: FineTune) -> tuple[int, int]:
    """(trainable, total) parameters for a fine-tuning method, counted on a model without weights."""
    model = build_on_meta(mc)
    total = sum(p.numel() for p in model.parameters())
    if ft.method == "freeze":
        return freeze_lower(model, ft.freeze_layers), total
    if ft.method == "lora":
        with torch.device("meta"):
            return apply_lora(model, ft.lora_rank, feed_forward=ft.lora_feed_forward), total
    return total, total


# ==== the step ======================================================================================


class TrainingStep(Step):
    id = "training"
    title = "Training"
    milestone = "M4"
    monitored = True
    summary = (
        "The model learns by predicting the next token of your text again and again, and adjusting its weights "
        "a little after each batch to reduce its error. Choose how long it trains and how it learns; the "
        "Training Monitor shows it learning."
    )
    Config = TrainingConfig
    runnable = True
    run_label = "Start training"
    rerun_label = "Start new training run"
    stale_since = "the last training"
    stale_hint = "Start a new training run to train with the changes. The checkpoints so far are kept."
    stale_warns = False
    cancel_label = "Stop and keep the model"

    def substeps(self, task: str) -> list[Substep]:
        return [
            Substep(
                id="length",
                title="How long",
                summary="How many steps the model trains and how much text it reads per step.",
                groups=["Length"],
            ),
            Substep(
                id="method",
                title="How it adapts",
                summary="Which weights keep learning from your new text. Heimgeist picks what suits your model.",
                groups=["Fine-tuning"],
                kinds=["finetune"],
            ),
            Substep(
                id="optimisation",
                title="How it learns",
                summary="How the weights are adjusted after each batch. Heimgeist picks settings that suit your "
                "model; the \"?\" next to a setting says why.",
                groups=["Optimisation"],
            ),
            Substep(
                id="train",
                title="Train",
                summary="Start training; the Training Monitor shows the loss, the model's writing and how hard the "
                "computer works. You can stop at any time and keep what it has learned.",
                final=True,
            ),
        ]

    def substep_blocked(self, substep_id: str, cfg: TrainingConfig, ctx: StepContext) -> str | None:
        if substep_id == "length" and not model_source.ready(ctx):
            return model_source.not_ready_message(ctx)
        return None

    def run_signature(self, cfg: TrainingConfig, ctx: StepContext) -> Any:
        # Settings that do not change the model leave earlier results current; the cloud GPU only matters there.
        skip = {"keep_awake", "resume", "checkpoint_minutes", "remote_hours"}
        own = cfg.model_dump(mode="json", exclude=skip if cfg.device == remote.REMOTE else skip | {"remote_gpu"})
        if model_source.is_finetune(ctx):
            return {"training": own}
        emb, arch = ctx.config("embeddings"), ctx.config("architecture")
        return {"training": own, "embeddings": emb.model_dump(mode="json") if emb else None,
                "precision": getattr(arch, "precision", "auto")}

    def _resolve(self, cfg: TrainingConfig, ctx: StepContext) -> tuple[TrainConfig, list[TrainChoice]]:
        base = model_source.base_info(ctx) if model_source.is_finetune(ctx) else None
        arch = None if base else ctx.config("architecture")
        precision = getattr(arch, "precision", "auto")
        return resolve(cfg, model_source.d_model(ctx) or 256, model_source.context_length(ctx) or 256, base,
                       precision, ctx.project.phase)

    def _finetune(self, cfg: TrainingConfig, ctx: StepContext) -> tuple[FineTune, list[TrainChoice]] | None:
        base = model_source.base_info(ctx) if model_source.is_finetune(ctx) else None
        return resolve_finetune(cfg, base) if base else None

    # ---- live guidance --------------------------------------------------------------------------------

    def options(self, cfg: TrainingConfig, ctx: StepContext) -> dict[str, list[Option]]:
        def auto_choice(field: str) -> TrainChoice | None:
            reset = None if field in NUMERIC_AUTO else "auto"
            probe = cfg.model_copy(update={field: reset})
            _, choices = self._resolve(probe, ctx)
            ft = self._finetune(probe, ctx)
            choices = choices + (ft[1] if ft else [])
            return next((c for c in choices if c.field == field), None)

        def auto_of(field: str) -> str:
            c = auto_choice(field)
            return c.shown if c else ""

        def opts(field: str, labels: dict[str, str]) -> list[Option]:
            auto_value = None if not labels else "auto"
            c = auto_choice(field)
            return [Option(value=auto_value, label=f"Automatic ({c.shown if c else ''})",
                           resolved=c.value if c and not labels else None, why=c.reason if c else None),
                    *(Option(value=k, label=v) for k, v in labels.items())]

        out = {
            "optimizer": opts("optimizer", OPTIMIZERS),
            "schedule": opts("schedule", SCHEDULES),
            # only hardware this computer has: picking one it lacks would fail
            "device": opts("device", {**{d: DEVICES[d] for d in ("cpu", "mps", "cuda") if d in available_devices()},
                                      remote.REMOTE: remote.LABEL}),
            **{f: opts(f, {}) for f in ("learning_rate", "min_lr_ratio", "warmup_steps", "weight_decay", "grad_clip",
                                        "eval_every", "accumulation")},
        }
        if cfg.device == remote.REMOTE:
            tc, _ = self._resolve(cfg, ctx)
            pick = self._cloud_gpu(cfg, ctx, tc)
            gpus, _ = remote.catalog()
            out["remote_gpu"] = [
                Option(value="auto", label=f"Automatic ({remote.label(pick.gpu) if pick.gpu and pick.auto else '–'})",
                       why=pick.reason if pick.auto else None),
                *(Option(value=g.id, label=remote.label(g)) for g in gpus),
            ]
        ft = self._finetune(cfg, ctx)
        if ft is not None:
            base = model_source.base_info(ctx)
            assert base is not None
            mc = ModelConfig(**base["model_config"])

            def share(method: str, **kw: Any) -> str:
                f = FineTune(**{**ft[0].__dict__, "method": method, **kw})
                n, total = trainable_parameters(mc, f)
                return f"{n:,} of {total:,} parameters learn ({n / total:.1%})."

            auto = auto_of("method")
            out["method"] = [
                Option(value="auto", label=f"Automatic ({auto})",
                       description="Heimgeist picks the method that suits your model.",
                       why=(auto_choice("method") or TrainChoice("", "", "", True, "")).reason or None),
                Option(value="full", label=METHODS["full"],
                       description="Every weight keeps learning. " + share("full")),
                Option(value="freeze", label=METHODS["freeze"],
                       description="Embeddings and lower blocks stay fixed. "
                       + share("freeze", freeze_layers=ft[0].freeze_layers or max(1, mc.n_layers // 2))),
                Option(value="lora", label=METHODS["lora"],
                       description="Small extra matrices learn the change; folded into the weights at the end. "
                       + share("lora", lora_rank=ft[0].lora_rank or max(1, min(8, mc.d_model // 8)))),
            ]
            out["freeze_layers"] = opts("freeze_layers", {})
            out["lora_rank"] = opts("lora_rank", {})
            out["dropout"] = opts("dropout", {})
        return out

    def guide(self, cfg: TrainingConfig, ctx: StepContext) -> list[Panel]:
        tc, _ = self._resolve(cfg, ctx)
        return [Panel(
            type="lr_schedule",
            title="Learning rate over the run",
            substep="optimisation",
            data={"points": _lr_points(tc), "steps": tc.steps, "warmup": tc.warmup_steps},
        )]

    def check(self, cfg: TrainingConfig, ctx: StepContext) -> list[Finding]:
        out: list[Finding] = []
        if not model_source.ready(ctx):
            out.append(Finding(level="error", message=model_source.not_ready_message(ctx)))
        tc, _ = self._resolve(cfg, ctx)
        out += self._check_finetune(cfg, ctx, tc)
        cloud = cfg.device == remote.REMOTE
        if cloud:
            out += self._check_cloud(cfg, ctx, tc)
        elif cfg.device != "auto" and cfg.device not in available_devices():
            out.append(Finding(level="error", params=["device"], fix={"device": "auto"},
                               message=f"{DEVICES[cfg.device]} is not available on this computer."))
        tokens = model_source.train_tokens(ctx)
        if tokens is not None and not model_source.is_finetune(ctx):
            if tokens <= tc.seq_len + 1:
                out.append(Finding(level="error", params=["steps"],
                                   message=f"The training text has only {tokens:,} tokens, less than one context "
                                   f"of {tc.seq_len} tokens. Use more text or a shorter context length."))
            else:
                epochs = tc.steps * tc.tokens_per_step / tokens
                if epochs > 30:
                    out.append(Finding(
                        level="warning", params=["steps"],
                        message=f"The model would read the training text about {epochs:,.0f} times. Long before "
                        "that it memorises it; watch the validation loss rise. Fewer steps or more text help.",
                        fix={"steps": max(1, round(10 * tokens / tc.tokens_per_step))},
                    ))
                elif epochs < 0.3:
                    out.append(Finding(
                        level="info", params=["steps"],
                        message=f"The model sees only about {epochs:.0%} of the training text. Fine for a quick "
                        "test; train longer for a good model.",
                    ))
        if cfg.learning_rate is not None and tc.optimizer != "sgd" and cfg.learning_rate > 3e-3:
            out.append(Finding(
                level="warning", params=["learning_rate"], fix={"learning_rate": None},
                message=f"A learning rate of {cfg.learning_rate:g} is high for Adam-type optimisers; the loss may "
                "jump around or explode.",
            ))
        out += self._check_checkpoint(cfg, ctx)
        if cfg.keep_awake and not cloud and hardware.keep_awake_method() is None:
            out.append(Finding(level="info", params=["keep_awake"],
                               message="This computer offers no way to stay awake that Heimgeist can use. Turn off "
                               "sleep in the system settings for long runs."))
        need = self._memory(ctx, tc)
        if need is not None and not cloud:
            total, available = need["states"] + need["activations"], hardware.device_memory(tc.device)
            if available and total > available:
                out.append(Finding(
                    level="error" if total > 1.5 * available else "warning", params=["batch_size"],
                    fix={"batch_size": max(1, tc.batch_size // 2)},
                    message=f"Training needs about {total / 2**30:.1f} GB, but {DEVICES[tc.device]} can use "
                    f"{available / 2**30:.1f} GB. A smaller batch size or context length helps.",
                ))
            elif tc.device == "mps" and total > SHARED_MEMORY_SHARE * hardware.machine().ram:
                out.append(Finding(
                    level="warning", params=["batch_size"], fix={"batch_size": max(1, tc.batch_size // 2)},
                    message=f"Training needs about {total / 2**30:.1f} GB of the computer's "
                    f"{hardware.machine().ram / 2**30:.0f} GB, which the graphics chip shares with every open "
                    "program. Once they no longer fit together, the computer swaps to disk and training slows down "
                    "many times over. Halve the batch size: smaller batches learn about as much per token, so double "
                    "the steps to read as much text.",
                ))
        if cfg.optimizer == "sgd":
            out.append(Finding(
                level="tip", params=["optimizer"], fix={"optimizer": "auto"},
                message="Transformers train slowly and unreliably with SGD: attention and embeddings need very "
                "different step sizes, which Adam-type optimisers adapt to on their own.",
            ))
        if tc.warmup_steps == 0 and cfg.steps > 100:
            out.append(Finding(
                level="tip", params=["warmup_steps"], fix={"warmup_steps": None},
                message="Without warm-up, the first big steps on random weights can throw training off.",
            ))
        return out

    # ---- checkpoints ----------------------------------------------------------------------------------

    def _checkpoint_key(self, cfg: TrainingConfig, ctx: StepContext, artifacts: Path) -> str:
        """Fingerprint of everything a checkpoint depends on: the settings and the earlier steps' outputs."""
        stamps = {}
        for sid in sorted({"data", model_source.tokenizer_step(ctx), model_source.model_step(ctx)}):
            meta = artifacts / sid / "meta.json"
            stamps[sid] = json.loads(meta.read_text()).get("finished_at") if meta.is_file() else None
        raw = json.dumps([self.run_signature(cfg, ctx), stamps], sort_keys=True, default=str)
        return hashlib.sha256(raw.encode()).hexdigest()[:16]

    def _check_checkpoint(self, cfg: TrainingConfig, ctx: StepContext) -> list[Finding]:
        if ctx.artifacts_dir is None:
            return []
        info = _checkpoint_info(ctx.artifacts_dir)
        if info is None:
            return []
        at = f"step {info['step']:,} of {info['steps']:,}, saved {_when(info['saved_at'])}"
        if info["key"] != self._checkpoint_key(cfg, ctx, ctx.artifacts_dir):
            return [Finding(level="info", message=f"There is a checkpoint ({at}) from other settings or data, so "
                            "training starts over. The checkpoint is replaced by the first new one.")]
        if not cfg.resume:
            return [Finding(level="info", params=["resume"], fix={"resume": True},
                            message=f"Training starts over, although there is a checkpoint ({at}).")]
        return [Finding(level="info", params=["resume"],
                        message=f"Training continues from the checkpoint ({at}).")]

    # ---- cloud GPU -----------------------------------------------------------------------------------

    def _cloud_gpu(self, cfg: TrainingConfig, ctx: StepContext, tc: TrainConfig) -> remote.Choice:
        need = self._memory(ctx, tc)
        return remote.choose(cfg.remote_gpu, need["states"] + need["activations"] if need else None)

    def _check_cloud(self, cfg: TrainingConfig, ctx: StepContext, tc: TrainConfig) -> list[Finding]:
        from heimgeist.remote import plugins

        if not plugins.ready():
            return [Finding(level="error", params=["device"],
                            message="RunPod is not set up yet. Open Plug-ins → Configure RunPod in the sidebar "
                            f"and enter: {', '.join(plugins.missing())}.")]
        out: list[Finding] = []
        pick = self._cloud_gpu(cfg, ctx, tc)
        if pick.gpu is None:
            out.append(Finding(level="error", params=["remote_gpu"], message=pick.reason))
        else:
            need = self._memory(ctx, tc)
            total = need["states"] + need["activations"] if need else 0
            if total > pick.gpu.memory_gb * 2**30:
                out.append(Finding(
                    level="error", params=["batch_size"], fix={"batch_size": max(1, tc.batch_size // 2)},
                    message=f"Training needs about {total / 2**30:.1f} GB, but the {pick.gpu.name} has "
                    f"{pick.gpu.memory_gb} GB. A smaller batch size, or a GPU with more memory, helps."))
            elif not pick.gpu.available:
                out.append(Finding(level="warning", params=["remote_gpu"], fix={"remote_gpu": "auto"},
                                   message=f"No {pick.gpu.name} is free in the volume's datacenter right now; "
                                   "starting may fail."))
            seconds = self._cloud_seconds(ctx, tc, pick)
            if seconds is not None and seconds / 3600 > cfg.remote_hours:
                out.append(Finding(
                    level="warning", params=["remote_hours"],
                    fix={"remote_hours": float(min(720, math.ceil(seconds / 3600 * 1.3)))},
                    message=f"Training may take about {_duration(seconds)}, but the machine is ended after "
                    f"{cfg.remote_hours:g} hours. Training then stops at its last checkpoint."))
        if plugins.direct():
            tokens = model_source.train_tokens(ctx) or 0
            size = tokens * 2  # tokens are kept as 16-bit numbers
            if size > DIRECT_LARGE:
                out.append(Finding(level="warning", params=["device"],
                                   message=f"Every run copies about {size / 2**30:.1f} GB of prepared text to its "
                                   "machine while the GPU is already billed. A network volume (Plug-ins → Configure "
                                   "RunPod) copies it once and keeps it for later runs."))
            out.append(Finding(level="info", params=["device"],
                               message="The machine starts first; then the prepared text, the starting weights and "
                               "the tokenizer are copied to its own disk. Results stay on the machine until "
                               "Heimgeist fetches them: if the machine is terminated or runs out of credit first, "
                               "they are lost."))
        else:
            out.append(Finding(level="info", params=["device"],
                               message="The prepared training text, the starting weights and the tokenizer are copied "
                               "to the RunPod network volume when training starts; later runs reuse them."))
        return out

    def _cloud_seconds(self, ctx: StepContext, tc: TrainConfig, pick: remote.Choice) -> float | None:
        mc = self._model_config(ctx)
        if mc is None or pick.gpu is None:
            return None
        n = sum(q.numel() for q in build_on_meta(mc).parameters())
        return remote.estimate_seconds(pick.gpu, n, tc.steps * tc.tokens_per_step)

    def _model_config(self, ctx: StepContext) -> ModelConfig | None:
        try:
            return model_source.model_config(ctx)
        except (ValueError, KeyError):
            return None

    def _memory(self, ctx: StepContext, tc: TrainConfig) -> dict[str, int] | None:
        mc = self._model_config(ctx)
        if mc is None:
            return None
        n = sum(q.numel() for q in build_on_meta(mc).parameters())
        return hardware.training_memory(mc, n, tc.batch_size, tc.seq_len, tc.precision)

    def _time(self, ctx: StepContext, tc: TrainConfig) -> Metric | None:
        mc = self._model_config(ctx)
        if mc is None:
            return None
        speed = hardware.measure_speed(mc, tc.batch_size, tc.seq_len, tc.device, tc.precision)
        if speed is None:
            return None
        step = tc.accumulation * speed.step
        n_evals = tc.steps // tc.eval_every + 1 + int(tc.steps * step / (EVAL_MINUTES * 60))
        each = 2 * tc.eval_batches * speed.forward + SAMPLE_NEW_TOKENS * speed.token
        seconds = speed.startup + tc.steps * step + n_evals * each
        return Metric(
            key="duration", label="Estimated training time", value=_duration(seconds),
            formula=f"{tc.steps:,} steps × {_secs(step)} + {n_evals} measurements × {_secs(each)}",
            help=text.DURATION,
        )

    def derive(self, cfg: TrainingConfig, ctx: StepContext) -> list[Metric]:
        tc, _ = self._resolve(cfg, ctx)
        per_step = tc.tokens_per_step
        machine = hardware.machine()
        cloud = cfg.device == remote.REMOTE
        if cloud:
            out = self._derive_cloud(cfg, ctx, tc)
        else:
            out = [m for m in [self._time(ctx, tc)] if m] + [
                Metric(key="hardware", label="Hardware", value=DEVICES[tc.device], formula=machine.summary()),
            ]
        need = self._memory(ctx, tc)
        pick = self._cloud_gpu(cfg, ctx, tc) if cloud else None
        if need is not None:
            available = (pick.gpu.memory_gb * 2**30 if pick and pick.gpu else None) if cloud \
                else hardware.device_memory(tc.device)
            out.append(Metric(
                key="memory", label="Memory for training", value=round((need["states"] + need["activations"])
                                                                        / 2**30, 2), unit="GB",
                formula=f"{need['states'] / 2**30:.2f} GB weights and optimiser + {need['activations'] / 2**30:.2f} "
                f"GB activations" + (f", of {available / 2**30:.0f} GB" if available else ""),
                help=text.MEMORY,
            ))
        out += [
            Metric(key="tokens_per_step", label="Tokens per step", value=per_step,
                   formula=f"{tc.batch_size} sequences × {tc.seq_len} tokens"
                   + (f" × {tc.accumulation} batches" if tc.accumulation > 1 else "")),
            Metric(key="tokens_total", label="Tokens read in total", value=per_step * tc.steps),
        ]
        tokens = model_source.train_tokens(ctx)
        if tokens:
            out.append(Metric(key="epochs", label="Times through the training text", value=round(
                per_step * tc.steps / tokens, 2), formula=f"the training text has {tokens:,} tokens"))
        ft = self._finetune(cfg, ctx)
        if ft is not None:
            base = model_source.base_info(ctx)
            assert base is not None
            n, total = trainable_parameters(ModelConfig(**base["model_config"]), ft[0])
            out.append(Metric(key="trainable", label="Parameters that learn", value=n,
                              formula=f"{n / total:.1%} of the model's {total:,} parameters"))
        return out

    def _derive_cloud(self, cfg: TrainingConfig, ctx: StepContext, tc: TrainConfig) -> list[Metric]:
        pick = self._cloud_gpu(cfg, ctx, tc)
        if pick.gpu is None:
            return [Metric(key="hardware", label="Hardware", value=remote.LABEL, formula=pick.reason)]
        g = pick.gpu
        out = []
        seconds = self._cloud_seconds(ctx, tc, pick)
        if seconds is not None:
            out += [
                Metric(key="duration", label="Estimated training time", value=f"about {_duration(seconds)}",
                       formula=f"6 × parameters × {tc.steps * tc.tokens_per_step:,} tokens ÷ "
                       f"({remote.tflops(g):g} TFLOPS × {remote.MFU:.0%})", help=text.REMOTE_DURATION),
                Metric(key="cost", label="Estimated cost", value=f"about ${seconds / 3600 * g.price_per_hour:,.2f}",
                       formula=f"{seconds / 3600:.1f} hours × ${g.price_per_hour:.2f} per hour, plus a few minutes "
                       "to start", help=text.REMOTE_COST),
            ]
        out.append(Metric(key="hardware", label="Hardware", value=f"{g.name} on RunPod",
                          formula=f"{g.memory_gb} GB · ${g.price_per_hour:.2f} per hour, on demand"))
        return out

    def _check_finetune(self, cfg: TrainingConfig, ctx: StepContext, tc: TrainConfig) -> list[Finding]:
        ft = self._finetune(cfg, ctx)
        if ft is None:
            return []
        f, _ = ft
        base = model_source.base_info(ctx)
        assert base is not None
        mc = base["model_config"]
        out: list[Finding] = []
        tokens = model_source.train_tokens(ctx)
        if tokens is not None:
            if tokens <= tc.seq_len + 1:
                out.append(Finding(level="error", params=["steps"],
                                   message=f"Your new text has only {tokens:,} tokens, less than one context of "
                                   f"{tc.seq_len} tokens. Add more text in step 1."))
            else:
                epochs = tc.steps * tc.tokens_per_step / tokens
                two = max(1, round(2 * tokens / tc.tokens_per_step))
                if epochs > 5:
                    out.append(Finding(
                        level="warning", params=["steps"], fix={"steps": two},
                        message=f"The model would read your new text about {epochs:,.0f} times. Fine-tuning "
                        f"usually needs 1–3 passes; more memorises the text. About 2 passes: {two:,} steps.",
                    ))
                elif epochs < 0.5:
                    out.append(Finding(
                        level="info", params=["steps"], fix={"steps": two},
                        message=f"The model reads only {epochs:.0%} of your new text. About 2 passes: {two:,} steps.",
                    ))
        if f.method == "freeze" and f.freeze_layers >= mc["n_layers"]:
            out.append(Finding(level="error", params=["freeze_layers"], fix={"freeze_layers": None},
                               message=f"Freezing all {mc['n_layers']} blocks leaves almost nothing to learn."))
        if f.method == "lora" and f.lora_rank > mc["d_model"] // 2:
            out.append(Finding(level="warning", params=["lora_rank"], fix={"lora_rank": None},
                               message=f"A rank of {f.lora_rank} is large for d_model {mc['d_model']}: LoRA then "
                               "trains about as many numbers as full fine-tuning, without its benefit."))
        if f.replay_fraction > 0 and not base.get("has_original_text"):
            out.append(Finding(level="error", params=["replay_fraction"], fix={"replay_fraction": 0.0},
                               message="The base came from a package, which contains no training text to mix in."))
        base_lr = (base.get("train_config") or {}).get("learning_rate")
        if cfg.learning_rate is not None and base_lr and f.method != "lora" and cfg.learning_rate > base_lr / 2:
            out.append(Finding(level="warning", params=["learning_rate"], fix={"learning_rate": None},
                               message=f"{cfg.learning_rate:g} is close to the base's own peak rate ({base_lr:g}). "
                               "Large steps can wipe out what the base learned."))
        return out

    # ---- training -------------------------------------------------------------------------------------

    def run(self, cfg: TrainingConfig, rc: RunContext) -> None:
        ctx, p = rc.ctx, rc.progress
        finetune = model_source.is_finetune(ctx)
        tok_dir, data_dir = rc.input_dir(model_source.tokenizer_step(ctx)), rc.input_dir("data")
        start = model_source.start_weights(rc.out_dir.parent, finetune)
        if not start.is_file():
            raise StepNotReady(model_source.not_ready_message(ctx))
        start_file = start
        # a machine started before Heimgeist was closed is followed again, whatever the setting says now
        cloud = cfg.device == remote.REMOTE or (rc.out_dir.parent / REMOTE_DIR / self.id / "remote.json").is_file()
        model_config = model_source.model_config(ctx)
        tc, choices = self._resolve(cfg, ctx)
        ft = self._finetune(cfg, ctx)
        base = model_source.base_info(ctx) if finetune else None
        if ft is not None:
            choices = choices + ft[1]
            model_config = ModelConfig(**{**model_config.to_json(), "dropout": ft[0].dropout})

        tok = load_tokenizer(tok_dir)
        eos = tok.ids[EOS]
        tokens_dir = rc.out_dir.parent / TOKENS_DIR
        token_files: dict[str, Path] = {}  # the file each split's tokens are in (copied for a cloud GPU)

        def stream(split: Path, what: str) -> TokenStream | None:
            """The split as tokens, read from disk; encoded first unless that was done before."""
            if not split.is_file() or split.stat().st_size == 0:
                return None
            tf = encoded(split, tokenizer_file(tok_dir), tokens_dir,
                         progress=lambda f: p(0.0, f"Turning the {what} into tokens… {f:.0%}"))
            token_files[what] = token_paths(split, tokenizer_file(tok_dir), tokens_dir)[0]
            # conversations: windows start at a record, so no answer is learned without its question
            return stream_of(tf)

        first = first_records(data_dir / "valid.jsonl", 1) or first_records(data_dir / "train.jsonl", 1)
        conversation = bool(first) and is_conversation(first[0])
        if conversation and not supports(tok):
            raise StepNotReady(NO_MARKERS)

        train_stream = stream(data_dir / "train.jsonl", "training text")
        if train_stream is None:
            raise StepNotReady("There is no training text.")
        valid_stream = stream(data_dir / "valid.jsonl", "validation text") or train_stream
        seq_len = min(tc.seq_len, len(train_stream) - 2, len(valid_stream) - 2)
        if seq_len < 8:
            raise StepNotReady("There is too little text to train on.")
        tc = TrainConfig(**{**tc.to_json(), "seq_len": seq_len})

        ft_spec = {k: getattr(ft[0], k) for k in ("method", "freeze_layers", "lora_rank", "lora_feed_forward")} \
            if ft is not None else None
        model, trainable, total = build_model(model_config, start_file, ft_spec)
        if conversation:  # the sample answers the first question, as the model will be asked later
            prompt_ids = question_ids(tok, first[0][QUESTION])
        else:
            prompt_ids = tok.encode(first[0]["text"])[:SAMPLE_PROMPT_TOKENS] or [eos]
        uniform = math.log(model_config.vocab_size)
        replay: TokenStream | None = None
        if ft is not None and ft[0].replay_fraction > 0:
            original = stream(rc.input_dir("base") / "original" / "train.jsonl", "original text")
            if original is not None and len(original) > seq_len + 2:
                replay = original
        artifacts = rc.out_dir.parent
        ck_dir, key = artifacts / CHECKPOINTS / self.id, self._checkpoint_key(cfg, ctx, artifacts)
        info = _checkpoint_info(artifacts)
        resume = None
        resume_file: Path | None = None  # a cloud GPU gets the file; the run's name is read from it here
        if cfg.resume and info is not None and info["key"] == key:
            p(0.0, f"Loading the checkpoint of step {info['step']:,}…")
            resume_file = ck_dir / CHECKPOINT_FILE
            # read lazily for a cloud GPU: only the history is needed here, not gigabytes of weights
            resume = torch.load(resume_file, map_location="cpu", weights_only=True, mmap=cloud)

        run_id = (resume or {}).get("history", {}).get("run_id") or datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        if cloud:
            resume = None
        main_share = 1.0 - (ft[0].replay_fraction if ft is not None and replay is not None else 0.0)
        # One epoch: the training text read once; the share drawn from the original text does not count.
        windows_per_pass = len(train_stream.packed(tc.seq_len)) if train_stream.aligned else \
            len(train_stream) / tc.seq_len
        steps_per_epoch = math.ceil(windows_per_pass / max(1.0, tc.batch_size * tc.accumulation * main_share))
        project_dir = artifacts.parent
        tok_src = model_source.tokenizer_dir_at(artifacts)
        data_cfg = ctx.config("data")
        data_info = {"files": list(getattr(data_cfg, "files", []) or []) or [getattr(data_cfg, "dataset", None)],
                     "train_tokens": len(train_stream), "available": data_available(artifacts / "data")}
        start = {"run": base["project_id"], "version": base.get("version")} \
            if base and base.get("source") == "project" and base.get("project_id") else None
        lineage = [base["name"], *base.get("lineage", [])] if base else []
        signature = self.run_signature(cfg, ctx)  # restoring a version brings these back, so it shows as current
        inputs = {d.name: json.loads((d / "meta.json").read_text())["finished_at"]
                  for d in (artifacts / s for s in ("data", "tokenizer", "architecture", "base"))
                  if (d / "meta.json").is_file()}

        def record(m_config: ModelConfig, h: History) -> dict[str, Any]:
            """What training.json holds, for the model and history as they are now."""
            return {
                "train_config": tc.to_json(),
                "model_config": m_config.to_json(),
                "finetune": {**ft[0].__dict__, "base": base["name"], "trainable": trainable, "total": total,
                             "reference": extra.reference, "replayed": replay is not None} if ft and base else None,
                "choices": [c.__dict__ for c in choices],
                "history": h.to_json(),
                "uniform_loss": uniform,
                "train_tokens": len(train_stream),
                "valid_tokens": len(valid_stream),
                "valid_is_train": valid_stream is train_stream,
                "conversation": conversation,
                "remote": extra.remote,
            }

        def version_info(h: History, kind: str, epoch: int | None = None) -> dict[str, Any]:
            # With Keep the best the weights are those of the best measurement, not of the last step: the loss
            # is that measurement's, and kept_step says which step the weights come from.
            kept = next((e for e in h.evals if e["step"] == h.best_step), None) if h.restored_best else None
            last = kept or (h.evals[-1] if h.evals else None)
            return {
                "kind": kind, "run": run_id, "step": h.steps_done, "steps": tc.steps,
                "epoch": epoch, "epochs": epochs if epoch else None, "kept_step": kept["step"] if kept else None,
                "tokens_seen": h.tokens_seen, "valid_loss": last["valid"] if last else None,
                "base": base["name"] if base else None, "lineage": lineage, "data": data_info, "from": start,
                "settings": cfg.model_dump(mode="json"), "signature": signature, "inputs": inputs,
            }

        epochs = math.ceil(tc.steps / steps_per_epoch)
        # One snapshot per epoch, but at most MAX_SNAPSHOTS a run (with many epochs, every few epochs), and only
        # after SNAPSHOT_MINUTES of training since the last one.
        snapshot_every = steps_per_epoch * max(1, math.ceil((epochs - 1) / MAX_SNAPSHOTS))

        def tell(fraction: float, message: str) -> None:
            """Show what happens; a stop asked for meanwhile ends training at its next step, as usual."""
            try:
                p(fraction, message)
            except Cancelled:
                stop["requested"] = True

        def save_snapshot(m: Transformer, h: History) -> None:
            """An epoch ended: keep the model as it is now as a version."""
            epoch = h.steps_done // steps_per_epoch
            tell(h.steps_done / tc.steps, f"Saving the model after epoch {epoch}…")
            weights = rc.out_dir / ".snapshot.pt"
            if ft is not None and ft[0].method == "lora":  # saved as the plain architecture, as at the end
                plain = copy.deepcopy(m).to("cpu")
                merge_lora(plain)
                state = plain.state_dict()
            else:
                state = {k: v.detach().to("cpu", copy=True) for k, v in m.state_dict().items()}
            torch.save(state, weights)
            try:
                versions.save(project_dir, model_file=weights, training=record(model_config, h),
                              tokenizer_dir=tok_src, info=version_info(h, "epoch", epoch))
            finally:
                weights.unlink(missing_ok=True)

        def save_checkpoint(state: dict[str, Any]) -> None:
            """Written to a temporary file first, so a crash while saving never leaves a broken checkpoint."""
            ck_dir.mkdir(parents=True, exist_ok=True)
            (ck_dir / CHECKPOINT_INFO).unlink(missing_ok=True)  # the old description must not outlive its file
            part = ck_dir / (CHECKPOINT_FILE + ".part")
            torch.save(state, part)
            os.replace(part, ck_dir / CHECKPOINT_FILE)
            (ck_dir / CHECKPOINT_INFO).write_text(json.dumps({
                "key": key, "step": state["history"]["steps_done"], "steps": tc.steps,
                "saved_at": datetime.now(UTC).isoformat(),
            }))

        extra = _Extra(
            reference=base["new_valid_loss"] if base else None,
            trainable=(trainable, total) if ft is not None else None,
            method=METHODS[ft[0].method] if ft is not None else None,
            conversation=conversation,
        )

        sample = make_sample(tok, prompt_ids, conversation)

        stop = {"requested": False}

        def on_progress(h: History, message: str) -> None:
            try:
                # the Training Monitor draws everything from this (api/app.py monitor_run)
                data = monitor_data(h.to_json(), tc.to_json(), uniform, extra)
                p(h.steps_done / tc.steps, message, live=[{"type": "monitor", "title": "", "data": data}])
            except Cancelled:
                stop["requested"] = True

        def train_cloud() -> History:
            """Train on a rented GPU: copy the inputs, start the machine, follow it, bring the results back.
            A run whose machine is still going (Heimgeist was closed meanwhile) is picked up again."""
            from heimgeist.remote import plugins
            from heimgeist.remote import session as rsession
            from heimgeist.remote.bundle import history_of, make_spec

            settings = plugins.load()
            direct = settings.storage_mode == "direct"
            provider, storage = plugins.provider(), None if direct else plugins.storage()
            record_dir = artifacts / REMOTE_DIR / self.id
            files = {
                "train": token_files["training text"],
                "valid": token_files.get("validation text"),
                "replay": token_files.get("original text") if replay is not None else None,
                "start": start_file, "tokenizer": tokenizer_file(tok_dir), "checkpoint": resume_file,
            }

            def spec_for(where: dict[str, str | None]) -> dict[str, Any]:
                return make_spec(run_id=run_id, train_config=tc, model_config=model_config, finetune=ft_spec,
                                 prompt_ids=prompt_ids, conversation=conversation, snapshot_every=snapshot_every,
                                 snapshot_seconds=SNAPSHOT_MINUTES * 60, files=where)

            def send(note: dict[str, Any]) -> None:
                """A direct run: copy the files to the machine; a machine that cannot get them is ended."""
                try:
                    sess.send(note, spec_for(sess.keys_for(files)), files)
                except BaseException:
                    sess._end(note)
                    sess.clean_up(note)
                    if stop["requested"]:
                        raise Cancelled() from None
                    raise

            def report(fraction: float | None, message: str, history: dict[str, Any] | None) -> None:
                try:
                    if history:
                        hh = history_of(history) or History()
                        data = monitor_data(hh.to_json(), tc.to_json(), uniform, extra)
                        p(fraction if fraction is not None else hh.steps_done / tc.steps, message,
                          live=[{"type": "monitor", "title": "", "data": data}])
                    else:
                        p(fraction, message)
                except Cancelled:
                    stop["requested"] = True

            sess = rsession.Session(provider, storage, record_dir, rc.out_dir / ".remote", report,
                                    lambda: stop["requested"], run_key=project_dir.name)
            note = rsession.read_note(record_dir)
            if note is None:
                pick = self._cloud_gpu(cfg, ctx, tc)
                if pick.gpu is None:
                    raise StepNotReady(pick.reason)
                g = pick.gpu
                target = rsession.Target(
                    gpu=g.id, gpu_name=g.name, price_per_hour=g.price_per_hour, max_hours=cfg.remote_hours,
                    image=plugins.pinned_image(), datacenter=settings.datacenter, volume_id=settings.volume_id,
                    direct=direct,
                    disk_gb=_disk_gb(files, start_file) if direct else 20)
                if direct:  # the machine first: the files go to its own disk once it answers
                    note = sess.launch(spec_for(sess.keys_for(files)), target, name=project_dir.name)
                    send(note)
                else:
                    try:
                        where = sess.upload(files)
                    except InterruptedError:
                        raise Cancelled() from None
                    if stop["requested"]:
                        raise Cancelled()
                    note = sess.launch(spec_for(where), target, name=project_dir.name)
            elif note.get("mode") == "direct":  # picked up again: its files are on its machine
                sess.storage = rsession.worker_storage(provider, note)
                if not note.get("sent"):  # Heimgeist closed while copying: copy again
                    send(note)
            extra.remote = {"provider": "RunPod", "gpu": note.get("gpu_name"), "pod": note.get("pod"),
                            "price_per_hour": note.get("price_per_hour"), "datacenter": note.get("datacenter"),
                            "started": note.get("started")}
            outcome = sess.follow(note, note.get("steps") or tc.steps)
            extra.remote["cost"] = outcome.cost
            for step_no, path, hist in outcome.snapshots:  # epoch snapshots become versions, as here
                hh = history_of(hist) or History(run_id=run_id, steps_done=step_no)
                versions.save(project_dir, model_file=path, training=record(model_config, hh), tokenizer_dir=tok_src,
                              info=version_info(hh, "epoch", step_no // steps_per_epoch))
            if outcome.checkpoint is not None and outcome.checkpoint_info:
                ck_dir.mkdir(parents=True, exist_ok=True)
                (ck_dir / CHECKPOINT_INFO).unlink(missing_ok=True)
                os.replace(outcome.checkpoint, ck_dir / CHECKPOINT_FILE)
                (ck_dir / CHECKPOINT_INFO).write_text(json.dumps({
                    "key": key, "step": outcome.checkpoint_info.get("step"), "steps": tc.steps,
                    "saved_at": outcome.checkpoint_info.get("saved_at") or datetime.now(UTC).isoformat(),
                }))
            h = history_of(outcome.history) or History(run_id=run_id)
            if outcome.model is not None:
                shutil.move(outcome.model, rc.out_dir / "model.pt")
            sess.clean_up(note)
            shutil.rmtree(rc.out_dir / ".remote", ignore_errors=True)
            if outcome.model is None and outcome.status != "diverged":
                at = f"Training ended at step {h.steps_done:,} of {tc.steps:,}."
                again = (f" It can continue from the checkpoint of step {outcome.checkpoint_info['step']:,}: start "
                         "training again." if outcome.checkpoint is not None and outcome.checkpoint_info else "")
                cost = f" The machine cost about ${outcome.cost:.2f}." if outcome.cost is not None else ""
                why = "The cloud machine was ended." if outcome.status == "terminated" else \
                    (outcome.error or "The cloud machine stopped without results.")
                raise ValueError(f"{why} {at}{again}{cost}")
            return h

        if cloud:
            h = train_cloud()
        else:
            with hardware.keep_awake(cfg.keep_awake) as awake:
                extra.awake = awake
                p(0.0, f"Training on {DEVICES[tc.device]}…")
                h = train(model, train_stream, valid_stream, tc, on_progress=on_progress, sample=sample,
                          should_stop=lambda: stop["requested"], replay_stream=replay, checkpoint=save_checkpoint,
                          resume=resume, snapshot=save_snapshot, snapshot_every=snapshot_every,
                          snapshot_seconds=SNAPSHOT_MINUTES * 60, run_id=run_id)
            del resume
        if not h.stopped_early and not h.diverged:
            shutil.rmtree(ck_dir, ignore_errors=True)  # finished: nothing left to continue
        if h.diverged:
            raise ValueError(f"Training diverged at step {h.steps_done + 1}: the loss became infinite. Lower the "
                             "learning rate (or turn gradient clipping on) and try again.")
        if not cloud:  # a cloud GPU brought its model back already
            model.to("cpu")
            if ft is not None and ft[0].method == "lora":
                merge_lora(model)  # back to the plain architecture: evaluation and export need nothing special
            torch.save(model.state_dict(), rc.out_dir / "model.pt")
        training_record = record(model_config, h)
        (rc.out_dir / "training.json").write_text(json.dumps(training_record, ensure_ascii=False))
        tell(1.0, "Saving this model as a version…")
        saved = versions.save(project_dir, model_file=rc.out_dir / "model.pt", training=training_record,
                              tokenizer_dir=tok_src, info=version_info(h, "stopped" if h.stopped_early else "final"))
        (rc.out_dir / versions.CURRENT).write_text(json.dumps({"id": saved["id"]}))

    def cloud_inputs(self, ctx: StepContext, artifacts: Path,
                     progress: Callable[[float | None, str], None]) -> dict[str, Path | None]:
        """The files a cloud GPU trains from, encoded first if needed: the same a run copies, so copying them
        ahead of time saves the run the wait."""
        finetune = model_source.is_finetune(ctx)
        tok_dir, data_dir = artifacts / model_source.tokenizer_step(ctx), artifacts / "data"
        start = model_source.start_weights(artifacts, finetune)
        if not start.is_file() or not (tok_dir / model_source.MANIFEST).is_file():
            raise StepNotReady(model_source.not_ready_message(ctx))
        tok_file = tokenizer_file(tok_dir)
        out: dict[str, Path | None] = {"train": None, "valid": None, "replay": None}
        splits = [("train", data_dir / "train.jsonl", "training text"),
                  ("valid", data_dir / "valid.jsonl", "validation text")]
        ft = self._finetune(ctx.configs[self.id], ctx)  # type: ignore[arg-type]
        if ft is not None and ft[0].replay_fraction > 0:
            splits.append(("replay", artifacts / "base" / "original" / "train.jsonl", "original text"))
        for role, split, what in splits:
            if split.is_file() and split.stat().st_size:
                encoded(split, tok_file, artifacts / TOKENS_DIR,
                        progress=lambda f, w=what: progress(None, f"Turning the {w} into tokens… {f:.0%}"))
                out[role] = token_paths(split, tok_file, artifacts / TOKENS_DIR)[0]
        if out["train"] is None:
            raise StepNotReady("There is no training text.")
        return {**out, "start": start, "tokenizer": tok_file}

    def report(self, cfg: TrainingConfig, out_dir: Path, ctx: StepContext) -> list[Panel]:
        f = out_dir / "training.json"
        if not f.is_file():
            return []
        r = json.loads(f.read_text())
        tc = TrainConfig(**r["train_config"])
        h = History(**r["history"])
        ft = r.get("finetune")
        extra = _Extra(reference=ft["reference"], trainable=(ft["trainable"], ft["total"]),
                       method=METHODS[ft["method"]]) if ft else _Extra()
        extra.conversation = bool(r.get("conversation"))
        return _panels(h, tc, r["uniform_loss"], live=False, extra=extra)


# ==== checkpoints ==================================================================================


CHECKPOINT_FILE = "checkpoint.pt"
CHECKPOINT_INFO = "checkpoint.json"


def _disk_gb(files: dict[str, Path | None], start: Path) -> int:
    """Disk for a machine without a network volume: the inputs, plus checkpoints (weights and two optimiser
    averages, with the best weights), the snapshots and the final model, with room to spare."""
    from heimgeist.remote.bundle import token_files as parts_of

    inputs = sum(p.stat().st_size for role, f in files.items() if f is not None
                 for p in (parts_of(f) if role in ("train", "valid", "replay") else [f]))
    weights = start.stat().st_size
    need = inputs + weights * (4 + MAX_SNAPSHOTS + 2)
    return max(20, math.ceil(need * 1.3 / 2**30) + 10)


def _checkpoint_info(artifacts: Path) -> dict[str, Any] | None:
    d = artifacts / CHECKPOINTS / TrainingStep.id
    try:
        info = json.loads((d / CHECKPOINT_INFO).read_text())
    except (OSError, ValueError):
        return None
    return info if (d / CHECKPOINT_FILE).is_file() else None


def _when(iso: str) -> str:
    """A moment as local time: "14:05" today, else "Mon 3 Mar, 14:05"."""
    t = datetime.fromisoformat(iso).astimezone()
    return f"{t:%H:%M}" if t.date() == datetime.now().astimezone().date() else f"{t:%a} {t.day} {t:%b}, {t:%H:%M}"


def _clock(s: float) -> str:
    """A length of time, exact to the minute: "2 h 05 min"."""
    m = int(s // 60)
    if m < 1:
        return f"{int(s)} s"
    return f"{m} min" if m < 60 else f"{m // 60} h {m % 60:02d} min"


def _secs(s: float) -> str:
    return f"{s * 1000:.0f} ms" if s < 1 else f"{s:.1f} s"


def _duration(s: float) -> str:
    if s < 60:
        return f"about {max(1, round(s))} s"
    m = round(s / 60)
    if m < 60:
        return f"about {m} min"
    return f"about {m // 60} h {m % 60} min"


def _lr_points(tc: TrainConfig, n: int = 120) -> list[dict[str, float]]:
    steps = sorted({0, *(round(i * (tc.steps - 1) / max(1, n - 1)) for i in range(n)), max(0, tc.warmup_steps - 1)})
    return [{"step": s + 1, "lr": lr_at(s, tc)} for s in steps if s < tc.steps]


@dataclass
class _Extra:
    """What fine-tuning adds to the training panels."""

    reference: float | None = None  # the base model's loss on the new validation text
    trainable: tuple[int, int] | None = None  # (parameters that learn, all parameters)
    method: str | None = None
    awake: bool = False  # the computer is kept from sleeping (only while training runs)
    conversation: bool = False  # questions and answers: only the answers are learned and measured
    remote: dict[str, Any] | None = None  # trained on a cloud GPU: provider, GPU, price, machine


def _panels(h: History, tc: TrainConfig, uniform: float, live: bool, extra: _Extra | None = None) -> list[Panel]:
    extra = extra or _Extra()
    best = next((e for e in h.evals if e["step"] == h.best_step), None) if h.restored_best else None
    last = best or (h.evals[-1] if h.evals else None)
    items: list[dict[str, Any]] = [
        {"label": "Steps", "value": f"{h.steps_done:,} of {tc.steps:,}"},
        {"label": "Tokens read", "value": h.tokens_seen},
    ]
    if extra.trainable:
        n, total = extra.trainable
        items.append({"label": "Parameters that learn", "value": f"{n:,} ({n / total:.1%})"})
    if last:
        items += [
            {"label": "Validation loss", "value": round(last["valid"], 3)},
            {"label": "Perplexity", "value": round(math.exp(min(last["valid"], 50)), 1)},
        ]
    if h.seconds:
        items.append({"label": "Time so far" if live else "Training time", "value": _clock(h.seconds)})
        left = h.seconds_per_step * (tc.steps - h.steps_done)
        if live and h.seconds_per_step and left > 0:
            finish = datetime.fromtimestamp(time.time() + left, UTC).isoformat()
            items += [{"label": "Time left", "value": _clock(left)},
                      {"label": "Finishes around", "value": _when(finish)}]
        items.append({"label": "Tokens per second", "value": round(h.tokens_seen / h.seconds)})
    note = " The computer is kept awake until training ends." if live and extra.awake else ""
    if h.stopped_early:
        note = (" Stopped early: the model keeps what it learned until then. Starting again with the same settings "
                f"continues from step {h.steps_done:,}.")
    if h.resumed_from:
        note += f" Continued from the checkpoint at step {h.resumed_from:,}."
    if live and h.checkpoint_step and h.checkpoint_time:
        saved = datetime.fromtimestamp(h.checkpoint_time, UTC).isoformat()
        note += f" Last checkpoint: step {h.checkpoint_step:,} at {_when(saved)}."
    if best:
        note += (f" Validation loss was lowest at step {best['step']:,}; the model was set back to those weights "
                 "(Keep the best).")
    if extra.reference is not None:
        items.append({"label": "Base model's loss", "value": round(extra.reference, 3)})
    panels = [
        Panel(
            type="metrics",
            title="Training so far" if live else "Your trained model",
            help="Perplexity is e^loss: the model is as unsure as if it chose among that many tokens. It starts near "
            "the vocabulary size and falls as the model learns.",
            data={"items": items, "note": note.strip() or None},
        ),
        Panel(
            type="loss_curve",
            title="Loss",
            help="Training loss (on the batches it learns from) and validation loss (on text it never trains on). "
            "When validation loss stops falling while training loss keeps falling, the model starts memorising. "
            "The dashed line is uniform guessing."
            + (text.ANSWER_LOSS if extra.conversation else ""),
            data={"points": h.points, "evals": h.evals, "uniform": uniform, "steps": tc.steps,
                  "reference": {"label": "Base model before fine-tuning", "value": extra.reference}
                  if extra.reference is not None else None,
                  "best_step": h.best_step if h.restored_best else None},
        ),
        Panel(
            type="samples",
            title="What the model writes",
            help=(f"The first question of the validation text, answered by the model at each measurement "
                  f"(temperature {SAMPLE_TEMPERATURE}, at most {SAMPLE_NEW_TOKENS} tokens)." if extra.conversation else
                  f"The same prompt from the validation text, continued by the model at each measurement "
                  f"(temperature {SAMPLE_TEMPERATURE})."),
            data={"samples": [{**s["text"], "label": f"Step {s['step']:,}"} for s in reversed(h.samples)]},
        ),
    ]
    return panels


# ==== the training monitor ==========================================================================


HISTORY_DEFAULTS: dict[str, Any] = {
    "points": [], "evals": [], "samples": [], "steps_done": 0, "tokens_seen": 0, "seconds": 0.0,
    "seconds_per_step": 0.0, "stopped_early": False, "diverged": False, "best_step": None, "restored_best": False,
    "resumed_from": None, "checkpoint_step": None, "checkpoint_time": None, "snapshots": [], "perf": [],
}


def monitor_data(history: dict[str, Any], train_config: dict[str, Any], uniform: float | None,
                 extra: _Extra | None = None, *, reference: float | None = None,
                 conversation: bool | None = None, remote_info: dict[str, Any] | None = None) -> dict[str, Any]:
    """Everything the Training Monitor draws, from a history (live or as saved in training.json)."""
    extra = extra or _Extra()
    device = train_config.get("device", "cpu")
    # A run saved by an older Heimgeist lacks the newer fields of its history: the monitor reads them as empty.
    history = {**HISTORY_DEFAULTS, **history}
    return {
        "history": history,
        "steps": train_config.get("steps"),
        "tokens_per_step": train_config.get("batch_size", 0) * train_config.get("seq_len", 0)
        * (train_config.get("accumulation") or 1),
        "device": device, "device_label": DEVICES.get(device, device),
        "precision": train_config.get("precision"), "batch_size": train_config.get("batch_size"),
        "seq_len": train_config.get("seq_len"), "learning_rate": train_config.get("learning_rate"),
        "uniform": uniform,
        "reference": extra.reference if extra.reference is not None else reference,
        "conversation": extra.conversation if conversation is None else conversation,
        "awake": extra.awake,
        **_machine(device, extra.remote or remote_info),
    }


def _machine(device: str, remote_info: dict[str, Any] | None) -> dict[str, Any]:
    """What the run trained on: this computer, or a cloud GPU."""
    if not remote_info:
        return {"device_memory": hardware.device_memory(device), "machine": hardware.machine().summary(),
                "remote": None}
    return {"device_label": f"{remote_info.get('gpu')} ({remote_info.get('provider', 'cloud')})",
            "device_memory": None, "machine": f"{remote_info.get('provider', 'Cloud')} · {remote_info.get('gpu')}"
            + (f" · ${remote_info['price_per_hour']:.2f}/h" if remote_info.get("price_per_hour") else ""),
            "remote": remote_info}


def monitor_state(run_dir: Path, live: list[dict[str, Any]] | None) -> dict[str, Any] | None:
    """The monitor's data of a run: live while it trains, else from its training.json (None before)."""
    if live:
        panel = next((p for p in live if p.get("type") == "monitor"), None)
        if panel is not None:
            return panel["data"]
    f = run_dir / "artifacts" / TrainingStep.id / "training.json"
    try:
        r = json.loads(f.read_text())
    except (OSError, ValueError):
        return None
    ft = r.get("finetune") or {}
    return monitor_data(r.get("history") or {}, r.get("train_config") or {}, r.get("uniform_loss"),
                        reference=ft.get("reference"), conversation=bool(r.get("conversation")),
                        remote_info=r.get("remote"))


def resumable(run_dir: Path) -> dict[str, Any] | None:
    """The checkpoint a stopped run can continue from: its step and when it was saved."""
    info = _checkpoint_info(run_dir / "artifacts")
    return {"step": info.get("step"), "steps": info.get("steps"), "saved_at": info.get("saved_at")} if info else None
