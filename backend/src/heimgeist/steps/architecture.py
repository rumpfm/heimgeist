"""Step 4: the transformer's size and design, and building it to look inside before training."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch

from heimgeist.core import hardware
from heimgeist.core.model.design import LABELS, Design
from heimgeist.core.model.transformer import (
    ModelConfig,
    TraceStep,
    Transformer,
    build_on_meta,
    parameter_breakdown,
    parameter_groups,
    shape_flow,
    training_memory_bytes,
)
from heimgeist.core.tokenizers import Tokenizer
from heimgeist.core.tokenizers.model import EOS
from heimgeist.core.training import available_devices
from heimgeist.steps import architecture_help as text
from heimgeist.steps import model_design
from heimgeist.steps.base import (
    Finding,
    Metric,
    Option,
    Panel,
    Recommendation,
    RunContext,
    Step,
    StepConfig,
    StepContext,
    StepNotReady,
    Substep,
    param,
)
from heimgeist.steps.tokenizer import MANIFEST

PRECISIONS = {"fp32": "32-bit (float32)", "bf16": "16-bit (bfloat16)", "fp16": "16-bit (float16)"}
# Training tokens per parameter: below FIT_LOW the model is too large for its text, above FIT_HIGH it could grow.
FIT_LOW, FIT_HIGH = 5, 20
TRACE_LEN = 64  # tokens per sequence in the inspection batch
TRACE_BATCH = 4
SAMPLE_TOKENS = 40


class ArchitectureConfig(StepConfig):
    n_layers: int = param(
        4,
        label="Layers",
        help=text.LAYERS,
        group="Size",
        ge=1,
        le=96,
    )
    n_heads: int = param(
        4,
        label="Attention heads",
        help=text.HEADS,
        group="Size",
        ge=1,
        le=128,
    )
    activation: Literal["auto", "relu", "gelu", "swiglu"] = param(
        "auto",
        label="Activation",
        help=text.ACTIVATION,
        group="Design",
        advanced=True,
    )
    d_ff: int | None = param(
        None,
        label="Feed-forward size (d_ff)",
        help=text.D_FF,
        group="Design",
        advanced=True,
        ge=16,
        le=65_536,
    )
    norm: Literal["auto", "layernorm", "rmsnorm"] = param(
        "auto",
        label="Normalisation",
        help=text.NORM,
        group="Design",
        advanced=True,
    )
    norm_position: Literal["auto", "pre", "post"] = param(
        "auto",
        label="Norm position",
        help=text.NORM_POSITION,
        group="Design",
        advanced=True,
    )
    bias: Literal["auto", "on", "off"] = param(
        "auto",
        label="Bias terms",
        help=text.BIAS,
        group="Design",
        advanced=True,
    )
    dropout: float | None = param(
        None,
        label="Dropout",
        help=text.DROPOUT,
        group="Design",
        advanced=True,
        ge=0.0,
        le=0.9,
    )
    seed: int = param(
        0,
        label="Random seed",
        help=text.SEED,
        group="Design",
        advanced=True,
        ge=0,
    )
    precision: Literal["auto", "fp32", "bf16", "fp16"] = param(
        "auto",
        label="Training precision",
        help=text.PRECISION,
        group="Design",
        advanced=True,
    )


class ArchitectureStep(Step):
    id = "architecture"
    kinds = ("scratch",)
    title = "Architecture"
    milestone = "M3"
    summary = (
        "The transformer itself: how many blocks and attention heads it has, and how each block is built. Then "
        "build it and watch one batch of your text flow through it."
    )
    Config = ArchitectureConfig
    runnable = True
    run_label = "Build model"
    summary_page = True
    summary_file = "model.json"

    def substeps(self, task: str) -> list[Substep]:
        return [
            Substep(
                id="size",
                title="Size",
                summary="How many blocks are stacked, and how many attention heads each block has.",
                groups=["Size"],
            ),
            Substep(
                id="design",
                title="Design choices",
                summary="How each block of the decoder-only model is built. Heimgeist picks what suits your model "
                "and data; the settings marked expert change a choice.",
                help=text.MODEL_TYPE,
                groups=["Design"],
            ),
            Substep(
                id="build",
                title="Build & inspect",
                summary="Create the model with random weights, count its parameters exactly and send one batch of "
                "your text through it.",
                final=True,
            ),
        ]

    def run_signature(self, cfg: ArchitectureConfig, ctx: StepContext) -> Any:
        emb = ctx.config("embeddings")
        return {
            "architecture": cfg.model_dump(mode="json", exclude={"precision"}),
            "embeddings": emb.model_dump(mode="json") if emb else None,
        }

    # ---- live guidance --------------------------------------------------------------------------------

    def _design(self, cfg: ArchitectureConfig, ctx: StepContext) -> Design | None:
        try:
            return model_design.design(ctx, arch=cfg)
        except ValueError:
            return None

    def options(self, cfg: ArchitectureConfig, ctx: StepContext) -> dict[str, list[Option]]:
        def opts(field: str, choices: dict[str, str]) -> list[Option]:
            return model_design.auto_options(ctx, "architecture", field, choices, arch=cfg)

        return {
            "activation": opts("activation", LABELS["activation"]),
            "norm": opts("norm", LABELS["norm"]),
            "norm_position": opts("norm_position", LABELS["norm_position"]),
            "bias": opts("bias", {"on": "On", "off": "Off"}),
            "d_ff": opts("d_ff", {}),
            "dropout": opts("dropout", {}),
            "precision": [
                Option(value="auto", label=f"Automatic ({PRECISIONS[precision_for(ctx, None)[0]]})"),
                *(Option(value=k, label=v) for k, v in PRECISIONS.items()),
            ],
        }

    def guide(self, cfg: ArchitectureConfig, ctx: StepContext) -> list[Panel]:
        d = self._design(cfg, ctx)
        if d is None:
            return []
        precision, reason = precision_for(ctx, cfg)
        rows = [
            {"setting": "Model type", "choice": "Decoder-only", "highlight": False,
             "why": "Predicts the next token from the tokens before it, which is what continuing text needs. The "
             "\"?\" of Design choices explains the other types."},
        ] + [
            {
                "setting": c.label + (" (Embeddings step)" if c.step == "embeddings" else ""),
                "choice": c.shown + (" · automatic" if c.auto else ""),
                "why": c.reason,
                "highlight": not c.auto,
            }
            for c in d.choices
        ]
        vocab, real = model_design.vocab_size(ctx)
        rows.insert(1, {"setting": "Vocabulary (Tokenizer step)", "choice": f"{vocab:,} tokens", "highlight": False,
                        "why": "The size of the trained tokenizer: the token embeddings and the output have one row "
                        "per token." if real else "The size asked for in the Tokenizer step. The trained tokenizer "
                        "can end up a little smaller; the numbers here follow it once it is trained."})
        rows.append({"setting": "Training precision", "choice": PRECISIONS[precision]
                     + (" · automatic" if cfg.precision == "auto" else ""),
                     "why": reason, "highlight": cfg.precision != "auto"})
        panels = [
            Panel(
                type="table",
                title="Your model's design",
                substep="design",
                help="Automatic choices follow the model's size, the data and the hardware, and change with them. "
                "Rows in bold are set by hand.",
                data={
                    "columns": [
                        {"key": "setting", "label": "Setting", "numeric": False},
                        {"key": "choice", "label": "Choice", "numeric": False},
                        {"key": "why", "label": "Why", "numeric": False},
                    ],
                    "rows": rows,
                },
            )
        ]
        fit = size_fit(ctx, cfg, d)
        if fit is not None:
            panels.append(Panel(
                type="table",
                title="Size and training text",
                substep="design",
                help=text.SIZE_FIT,
                data={
                    "columns": [
                        {"key": "what", "label": "", "numeric": False},
                        {"key": "value", "label": "", "numeric": True},
                    ],
                    "rows": [
                        {"what": "Training tokens (D)", "value": f"{fit.tokens:,}"},
                        {"what": "Learnable parameters (N)", "value": f"{fit.params:,}"},
                        {"what": "Tokens per parameter (D / N)", "value": f"{fit.ratio:.1f}", "highlight": True},
                        {"what": f"Good fit (D / N from {FIT_LOW} to {FIT_HIGH})",
                         "value": f"{fit.tokens // FIT_HIGH:,} – {fit.tokens // FIT_LOW:,} parameters"},
                    ],
                    "note": fit.verdict,
                },
            ))
        model = build_on_meta(d.config)
        groups = parameter_groups(model)
        total = d.n_params
        panels += [
            Panel(
                type="architecture",
                title="Architecture",
                substep="design",
                help="The model as research papers draw it, drawn from the current settings. Text flows from the "
                "top to the bottom; the lines that bypass a part are residual connections, which add the part's "
                "input to its output.",
                data={"config": d.config.to_json(), "n_params": total, "params": _diagram_params(groups)},
            ),
            Panel(
                type="parameters",
                title="Parameters",
                substep="design",
                help=text.PARAMS + "\n\n" + text.WEIGHTS,
                data={
                    "total": total,
                    "layers": d.config.n_layers,
                    "groups": [{**g, "share": g["params"] / total if total else 0.0,
                                "weights": [{**w, "share": w["total"] / total if total else 0.0}
                                            for w in g["weights"]]}
                               for g in parameter_breakdown(model)],
                },
            ),
            Panel(
                type="table",
                title="Shapes through the model",
                substep="design",
                help=text.SHAPES,
                data={
                    "columns": [
                        {"key": "stage", "label": "Stage", "numeric": False},
                        {"key": "shape", "label": "Shape", "numeric": False},
                        {"key": "how", "label": "How", "numeric": False},
                    ],
                    "rows": shape_flow(d.config),
                    "note": f"B = windows per batch (Training step), T = tokens per window, up to the context "
                    f"length of {d.config.max_seq_len}.",
                },
            ),
        ]
        return panels

    def check(self, cfg: ArchitectureConfig, ctx: StepContext) -> list[Finding]:
        out: list[Finding] = []
        emb = ctx.config("embeddings")
        d_model = emb.d_model
        if d_model % cfg.n_heads:
            divisors = [h for h in (1, 2, 4, 8, 16, 32) if d_model % h == 0]
            closest = min(divisors, key=lambda h: (abs(h - cfg.n_heads), abs(d_model // h - 64)))
            out.append(Finding(
                level="error",
                message=f"d_model ({d_model}) is not divisible by {cfg.n_heads} heads. Each head gets d_model / "
                "n_heads dimensions, so this must be a whole number.",
                params=["n_heads"],
                fix={"n_heads": closest},
            ))
            return out
        head_dim = d_model // cfg.n_heads
        design = self._design(cfg, ctx)
        if design is None:
            out.append(Finding(
                level="error",
                message=f"Rotary positions rotate pairs of dimensions, so each head needs an even number of them "
                f"(now {head_dim}). Choose another number of heads.",
                params=["n_heads"],
            ))
            return out
        if head_dim < 16:
            out.append(Finding(
                level="warning",
                message=f"Each head has only {head_dim} dimensions. Below ~16, heads become too small to represent "
                "useful patterns; use fewer heads.",
                params=["n_heads"],
            ))
        elif head_dim > 256:
            out.append(Finding(
                level="tip",
                message=f"Each head has {head_dim} dimensions. More heads with 64-128 dimensions each usually "
                "work better.",
                params=["n_heads"],
            ))
        if cfg.d_ff is not None:
            ratio = cfg.d_ff / d_model
            if ratio < 1.5 or ratio > 8:
                out.append(Finding(
                    level="warning",
                    message=f"d_ff is {ratio:.1f} × d_model. Typical values are 2.7-4 ×.",
                    params=["d_ff"],
                    fix={"d_ff": None},
                ))
        if design.config.norm_position == "post" and cfg.n_layers > 6:
            out.append(Finding(
                level="warning",
                message="Deep post-norm transformers often diverge early in training unless the warm-up is long. "
                "Pre-norm is the safer choice.",
                params=["norm_position"],
                fix={"norm_position": "auto"},
            ))
        tokens = model_design.train_tokens(ctx)
        fit = size_fit(ctx, cfg, design)
        if fit is not None and fit.finding is not None:
            out.append(fit.finding)
        precision, _ = precision_for(ctx, cfg)
        device = training_device(ctx)
        if trains_remotely(ctx):
            pass  # the cloud GPU is not here to test: every GPU offered trains in all three formats
        elif not hardware.supports(device, precision):
            out.append(Finding(level="error", params=["precision"], fix={"precision": "auto"},
                               message=f"{PRECISIONS[precision]} does not train on this computer's "
                               f"{device.upper()}."))
        elif device == "cpu" and precision != "fp32":
            out.append(Finding(level="warning", params=["precision"], fix={"precision": "auto"},
                               message="Training runs on the CPU, which computes 16-bit numbers far slower than "
                               "32-bit ones on most computers."))
        if tokens is None:
            out.append(Finding(
                level="error",
                message="Train the tokenizer in step 2 first: building the model needs the real vocabulary and "
                "some of your text. You can already choose the settings.",
            ))
        return out

    def recommend(self, cfg: ArchitectureConfig, ctx: StepContext) -> list[Recommendation]:
        d = ctx.config("embeddings").d_model
        return [
            Recommendation(
                param="n_heads",
                value=max(1, d // 64),
                reason=f"About 64 dimensions per head (d_model {d} / 64), as in GPT-2, works well for small models.",
            ),
        ]

    def derive(self, cfg: ArchitectureConfig, ctx: StepContext) -> list[Metric]:
        d = self._design(cfg, ctx)
        if d is None:
            return []
        groups = [g for g in parameter_groups(build_on_meta(d.config)) if g["params"]]
        metrics = [
            Metric(key="params_total", label="Learnable parameters", value=d.n_params,
                   formula=" + ".join(f"{g['params']:,}" for g in groups) + " (parts below)",
                   help=text.PARAMS),
            *[Metric(key=f"params_{g['name']}", label=f"in {g['name'].lower()}", value=g["params"])
              for g in groups],
            Metric(key="head_dim", label="Numbers per head", value=d.config.head_dim,
                   formula=f"{d.config.d_model} ÷ {d.config.n_heads} heads"),
            Metric(key="train_memory", label="Weights and optimiser in training", value=round(
                training_memory_bytes(d.n_params) / 2**30, 2), unit="GB",
                formula=f"{d.n_params:,} × 16 bytes; the text in each batch comes on top (step 5)"),
        ]
        tokens = model_design.train_tokens(ctx)
        if tokens is not None:
            metrics.append(Metric(key="tokens_per_param", label="Training tokens per parameter",
                                  value=round(tokens / d.n_params, 2),
                                  formula=f"{tokens:,} tokens ÷ {d.n_params:,} parameters", help=text.SIZE_FIT))
        return metrics

    # ---- build -------------------------------------------------------------------------------------------

    def run(self, cfg: ArchitectureConfig, rc: RunContext) -> None:
        p = rc.progress
        ctx = rc.ctx
        tok_dir, data_dir = rc.input_dir("tokenizer"), rc.input_dir("data")
        if not (tok_dir / MANIFEST).is_file() or model_design.train_tokens(ctx) is None:
            raise StepNotReady("Train the tokenizer in step 2 first.")
        design = model_design.design(ctx, arch=cfg)
        p(0.1, "Loading the tokenizer and some text…")
        tok = load_tokenizer(tok_dir)
        texts = read_texts(data_dir / "valid.jsonl", 400) or read_texts(data_dir / "train.jsonl", 400)
        if not texts:
            raise StepNotReady("The prepared dataset has no text.")
        stream = [i for t in texts for i in [*tok.encode(t), tok.ids[EOS]]]
        t_len = min(TRACE_LEN, design.config.max_seq_len)
        n_seq = max(1, min(TRACE_BATCH, (len(stream) - 1) // t_len))
        if len(stream) < t_len + 1:
            t_len = len(stream) - 1
        ids = torch.tensor([stream[i * t_len : (i + 1) * t_len] for i in range(n_seq)])
        targets = torch.tensor([stream[i * t_len + 1 : (i + 1) * t_len + 1] for i in range(n_seq)])

        p(0.3, f"Building the model ({design.n_params:,} parameters)…")
        torch.manual_seed(cfg.seed)
        model = Transformer(design.config)
        model.eval()  # no dropout while inspecting

        p(0.6, "Sending one batch through the model…")
        trace: list[TraceStep] = []
        with torch.no_grad():
            _, loss = model(ids, targets, trace=trace)
        assert loss is not None
        attn = model.blocks[0].attn.last_weights if design.config.n_layers else None

        p(0.8, "Letting the untrained model write…")
        prompt_ids = tok.encode(texts[0])[:8] or [tok.ids[EOS]]
        gen = torch.Generator().manual_seed(cfg.seed)
        out_ids = model.generate(torch.tensor([prompt_ids]), SAMPLE_TOKENS, generator=gen)[0].tolist()

        result = {
            "config": design.config.to_json(),
            "choices": [c.__dict__ for c in design.choices],
            "n_params": design.n_params,
            "groups": parameter_groups(model),
            "trace": [s.__dict__ for s in trace],
            "batch": {"sequences": n_seq, "length": t_len},
            "loss": float(loss),
            "uniform_loss": math.log(design.config.vocab_size),
            "sample": split_sample(tok, prompt_ids, out_ids),
            "attention": _attention_example(attn, ids[0], tok) if attn is not None else None,
        }
        (rc.out_dir / "model.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
        torch.save(model.state_dict(), rc.out_dir / "initial_weights.pt")

    def report(self, cfg: ArchitectureConfig, out_dir: Path, ctx: StepContext) -> list[Panel]:
        """The summary page of the built model, from what the build wrote (not from the settings now)."""
        f = out_dir / "model.json"
        if not f.is_file():
            return []
        r = json.loads(f.read_text())
        c, total, groups = r["config"], r["n_params"], r["groups"]
        loss, uniform = r["loss"], r["uniform_loss"]
        layers, width, heads = c["n_layers"], c["d_model"], c["n_heads"]
        panels = [
            Panel(
                type="metrics",
                title="Your model",
                help=text.SUMMARY,
                data={
                    "items": [
                        {"label": "Learnable parameters", "value": total,
                         "formula": " + ".join(f"{_short(g['params'])} {g['name'].lower()}" for g in groups
                                               if g["params"])},
                        {"label": "Blocks", "value": layers, "formula": "attention + feed-forward, stacked"},
                        {"label": "Numbers per token", "value": width,
                         "formula": f"feed-forward widens to {c['d_ff']:,}"},
                        {"label": "Attention heads", "value": heads,
                         "formula": f"{width:,} ÷ {heads} = {width // heads} numbers each"},
                        {"label": "Context length", "value": c["max_seq_len"],
                         "formula": "tokens it reads at once"},
                        {"label": "Vocabulary", "value": c["vocab_size"], "formula": "from the Tokenizer step"},
                        {"label": "Training memory (GB)", "value": round(training_memory_bytes(total) / 2**30, 2),
                         "formula": "weights, gradients and optimizer state"},
                        {"label": "Loss before training", "value": round(loss, 3),
                         "formula": f"guessing uniformly: ln({c['vocab_size']:,}) = {uniform:.3f}"},
                    ],
                    "note": _summary_sentence(c, total, loss, uniform),
                },
            ),
            Panel(
                type="architecture",
                title="Architecture",
                help="The model as it was built, drawn as research papers draw it. Text flows from the top to the "
                "bottom; the lines that bypass a part are residual connections, which add the part's input to its "
                "output.",
                data={"config": c, "n_params": total, "params": _diagram_params(groups)},
            ),
        ]
        try:
            model = build_on_meta(ModelConfig(**c))
        except (TypeError, ValueError):  # written by an older version with other settings
            model = None
        if model is not None:
            panels.append(Panel(
                type="parameters",
                title="Where the parameters are",
                help=text.PARAMS + "\n\n" + text.WEIGHTS,
                data={
                    "total": total,
                    "layers": layers,
                    "groups": [{**g, "share": g["params"] / total if total else 0.0,
                                "weights": [{**w, "share": w["total"] / total if total else 0.0}
                                            for w in g["weights"]]}
                               for g in parameter_breakdown(model)],
                },
            ))
        if r.get("choices"):
            panels.append(Panel(
                type="table",
                title="How it was designed",
                help="Every setting the build used, with the reason for it. Automatic choices follow the model's "
                "size, the data and the hardware; rows in bold were set by hand.",
                data={
                    "columns": [
                        {"key": "setting", "label": "Setting", "numeric": False},
                        {"key": "choice", "label": "Choice", "numeric": False},
                        {"key": "why", "label": "Why", "numeric": False},
                    ],
                    "rows": [{"setting": ch["label"], "choice": ch["shown"] + (" · automatic" if ch["auto"] else ""),
                              "why": ch["reason"], "highlight": not ch["auto"]} for ch in r["choices"]],
                },
            ))
        batch = r.get("batch") or {}
        panels += [
            Panel(
                type="table",
                title="One batch through the model",
                help="A few pieces of validation text passed through the untrained model. Shapes are (pieces of "
                "text, tokens, numbers per token). RMS is the typical size of the numbers: it should stay in a "
                "similar range from stage to stage, or training starts unstable.",
                data={
                    "columns": [
                        {"key": "name", "label": "Stage", "numeric": False},
                        {"key": "shape", "label": "Shape", "numeric": False},
                        {"key": "rms", "label": "RMS", "numeric": True},
                        {"key": "note", "label": "What happens", "numeric": False},
                    ],
                    "rows": [
                        {**s, "shape": " × ".join(map(str, s["shape"])),
                         "rms": None if s["rms"] is None else round(s["rms"], 3)}
                        for s in r["trace"]
                    ],
                    "note": f"{batch['sequences']} pieces of {batch['length']} tokens each." if batch else None,
                },
            ),
            Panel(
                type="samples",
                title="What it writes before training",
                help="Random weights produce random tokens. After training, the same start should continue in the "
                "style of the training text.",
                data={"samples": [r["sample"]]},
            ),
        ]
        return panels


def _short(n: int) -> str:
    """12,345,678 -> 12.3M; 4,096 -> 4.1K."""
    if n >= 1_000_000:
        return f"{n / 1e6:.1f}M"
    if n >= 1_000:
        return f"{n / 1e3:.1f}K"
    return str(n)


def _summary_sentence(c: dict[str, Any], total: int, loss: float, uniform: float) -> str:
    """The built model in one or two plain sentences."""
    first = (f"A decoder-only transformer with {total / 1e6:,.1f} million learnable parameters: {c['n_layers']} "
             f"blocks, {c['d_model']:,} numbers per token and {c['n_heads']} attention heads, reading up to "
             f"{c['max_seq_len']:,} tokens at once.")
    if abs(loss - uniform) <= 0.5:
        second = (f"Untrained, its loss of {loss:.2f} is close to guessing uniformly ({uniform:.2f}), as it should "
                  "be with random weights; training should push it far below.")
    elif loss > uniform:
        second = (f"Untrained, its loss of {loss:.2f} is above guessing uniformly ({uniform:.2f}): the random "
                  "weights are confidently wrong, which training usually corrects in the first steps.")
    else:
        second = f"Untrained, its loss of {loss:.2f} is already below guessing uniformly ({uniform:.2f})."
    return f"{first} {second}"


# ==== helpers =======================================================================================


def training_device(ctx: StepContext) -> str:
    """Where step 5 will train: its own choice if available, otherwise the fastest hardware."""
    tc = ctx.config("training")
    devices = available_devices()
    chosen = getattr(tc, "device", "auto")
    return chosen if chosen in devices else devices[0]


def trains_remotely(ctx: StepContext) -> bool:
    """Step 5 trains on a rented cloud GPU, not on this computer."""
    return getattr(ctx.config("training"), "device", "auto") == "runpod"


def precision_for(ctx: StepContext, cfg: ArchitectureConfig | None) -> tuple[str, str]:
    """The number format training uses, and why. ``cfg`` None: what the automatic choice would be."""
    choice = cfg.precision if cfg is not None else "auto"
    if choice != "auto":
        return choice, "Set by hand."
    if trains_remotely(ctx):
        return "bf16", REMOTE_PRECISION
    return hardware.auto_precision(training_device(ctx))


REMOTE_PRECISION = ("The cloud GPUs offered compute 16-bit numbers much faster. bfloat16 keeps the range of 32-bit "
                    "numbers, so training stays stable without extra measures.")


@dataclass
class SizeFit:
    tokens: int
    params: int
    ratio: float
    verdict: str
    finding: Finding | None


def size_fit(ctx: StepContext, cfg: ArchitectureConfig, d: Design) -> SizeFit | None:
    """Whether the model's size suits the training text, by the rule explained in SIZE_FIT."""
    tokens = model_design.train_tokens(ctx)
    if tokens is None:
        return None
    n = d.n_params
    ratio = tokens / n
    low, high = tokens / FIT_HIGH, tokens / FIT_LOW  # parameters for a good fit

    def params(layers: int, d_model: int | None = None) -> int | None:
        emb = ctx.config("embeddings")
        if d_model is not None:
            emb = emb.model_copy(update={"d_model": d_model})
        try:
            return model_design.design(ctx, arch=cfg.model_copy(update={"n_layers": layers}), emb=emb).n_params
        except ValueError:
            return None

    one, two = params(1), params(2)
    if one is None or two is None:
        return None
    per_block, base = two - one, 2 * one - two

    def layers_for(target: float) -> int:
        best = max(1, min(96, round((target - base) / max(1, per_block))))
        return best

    middle = (low * high) ** 0.5
    if ratio < FIT_LOW:
        verdict = (f"Too large: {ratio:.1f} tokens per parameter. The model can memorise its training text instead "
                   "of learning from it.")
        target_layers = layers_for(middle)
        if base + per_block * target_layers <= high and target_layers < cfg.n_layers:
            advice = f"{target_layers} layers would give about {base + per_block * target_layers:,} parameters."
            fix: dict[str, Any] | None = {"n_layers": target_layers}
        else:
            fix = None
            advice = "Fewer layers alone are not enough."
            emb = ctx.config("embeddings")
            for width in (512, 384, 256, 192, 128, 96, 64, 48, 32):
                if width >= emb.d_model:
                    continue
                for layers in sorted({cfg.n_layers, 4, 2}, reverse=True):
                    n_small = params(layers, width)
                    if n_small is not None and n_small <= high:
                        advice += (f" An embedding size of {width} (step 3) with {layers} layers would give about "
                                   f"{n_small:,} parameters.")
                        break
                else:
                    continue
                break
            else:
                advice += " Even the smallest model is large for this text: more training text helps most."
        finding = Finding(level="warning" if ratio < 1 else "tip", params=["n_layers"], fix=fix,
                          message=f"{verdict} A good fit is {int(low):,} to {int(high):,} parameters for "
                          f"{tokens:,} training tokens. {advice}")
    elif ratio > FIT_HIGH:
        verdict = (f"Could be larger: {ratio:.1f} tokens per parameter. A larger model would learn more from this "
                   "text, if the training time allows.")
        target_layers = min(layers_for(middle), max(cfg.n_layers * 2, 2), 24)
        grow = target_layers > cfg.n_layers and base + per_block * target_layers <= high
        finding = Finding(
            level="tip", params=["n_layers"], fix={"n_layers": target_layers} if grow else None,
            message=f"{verdict} A good fit is {int(low):,} to {int(high):,} parameters"
            + (f"; {target_layers} layers would give about {base + per_block * target_layers:,}." if grow
               else "; a larger embedding size (step 3) adds most."),
        )
    else:
        verdict = f"A good fit: {ratio:.1f} tokens per parameter."
        finding = None
    return SizeFit(tokens, n, ratio, verdict, finding)


def _diagram_params(groups: list[dict[str, Any]]) -> dict[str, int]:
    """Parameter counts per part of the diagram, from the groups ``parameter_groups`` reports."""
    by_name = {g["name"]: g["params"] for g in groups}
    return {
        "tokens": by_name.get("Token embeddings", 0),
        "positions": by_name.get("Position embeddings", 0),
        "attention": by_name.get("Attention", 0),
        "feed_forward": by_name.get("Feed-forward", 0),
        "norm": by_name.get("Normalisation", 0),
        "head": by_name.get("Output layer", 0),
    }


def _meta_model(d: Design) -> Transformer:
    from heimgeist.core.model.transformer import build_on_meta

    return build_on_meta(d.config)


def tokenizer_file(tok_dir: Path) -> Path:
    manifest = json.loads((tok_dir / MANIFEST).read_text())
    first = next(iter(manifest["tokenizers"].values()))
    return tok_dir / first["file"]


def load_tokenizer(tok_dir: Path) -> Tokenizer:
    return Tokenizer.load(tokenizer_file(tok_dir))


def read_texts(path: Path, limit: int | None = None) -> list[str]:
    """The texts of a prepared split: all of them, unless a sample of ``limit`` is enough."""
    if not path.is_file():
        return []
    out = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                out.append(json.loads(line)["text"])
                if limit is not None and len(out) >= limit:
                    break
    return out


def first_records(path: Path, limit: int) -> list[dict[str, Any]]:
    """The first records of a prepared split, whole: a conversation keeps its question and answer apart."""
    out: list[dict[str, Any]] = []
    if not path.is_file():
        return out
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                out.append(json.loads(line))
                if len(out) >= limit:
                    break
    return out


def decode_texts(tok: Tokenizer, ids: list[int]) -> str:
    """Decode, showing the end-of-text token as a line break (the tokenizer itself drops it)."""
    eos = tok.ids[EOS]
    parts, current = [], []
    for i in ids:
        if i == eos:
            parts.append(current)
            current = []
        else:
            current.append(i)
    parts.append(current)
    return "\n".join(tok.decode(p) for p in parts)


def split_sample(tok: Tokenizer, prompt_ids: list[int], out_ids: list[int]) -> dict[str, str]:
    """Decode prompt and continuation together, so the space between them survives, then split the text."""
    prompt, full = decode_texts(tok, prompt_ids), decode_texts(tok, out_ids)
    if full.startswith(prompt):
        return {"prompt": prompt, "continuation": full[len(prompt):]}
    return {"prompt": prompt, "continuation": " " + decode_texts(tok, out_ids[len(prompt_ids):])}


def _attention_example(weights: torch.Tensor, ids: torch.Tensor, tok: Tokenizer, n: int = 16) -> dict[str, Any]:
    """Attention of the first block, first sequence, averaged over heads (kept for later visualisation)."""
    w = weights[0].mean(0)[:n, :n]
    return {
        "tokens": [tok.vocab[i] for i in ids[:n].tolist()],
        "weights": [[round(float(x), 4) for x in row] for row in w],
    }
