from typing import Literal

from heimgeist.core.model.design import LABELS
from heimgeist.steps import embeddings_help as text
from heimgeist.steps import model_design
from heimgeist.steps.base import Finding, Metric, Option, Step, StepConfig, StepContext, Substep, param


class EmbeddingsConfig(StepConfig):
    d_model: int = param(
        256,
        label="Embedding size (d_model)",
        help=text.D_MODEL,
        group="Embeddings",
        ge=16,
        le=8192,
    )
    tie_embeddings: Literal["auto", "on", "off"] = param(
        "auto",
        label="Weight tying",
        help=text.TIE,
        group="Embeddings",
        advanced=True,
    )
    max_seq_len: int = param(
        256,
        label="Context length",
        help=text.CONTEXT,
        group="Position",
        unit="tokens",
        ge=16,
        le=32_768,
    )
    positional_encoding: Literal["auto", "sinusoidal", "learned", "rope", "alibi"] = param(
        "auto",
        label="Positional encoding",
        help=text.POSITIONS,
        group="Position",
        advanced=True,
    )


class EmbeddingsStep(Step):
    id = "embeddings"
    kinds = ("scratch",)
    title = "Embeddings"
    milestone = "M3"
    summary = (
        "Each token is turned into a vector, and position information is added so the model knows the order."
    )
    Config = EmbeddingsConfig

    def substeps(self, task: str) -> list[Substep]:
        return [
            Substep(
                id="vectors",
                title="Token vectors",
                summary="How long the vector for each token is. Weight tying decides whether the output "
                "layer shares these vectors.",
                groups=["Embeddings"],
            ),
            Substep(
                id="positions",
                title="Positions",
                summary="How much text the model sees at once, and how it knows where each token stands.",
                groups=["Position"],
            ),
        ]

    def options(self, cfg: EmbeddingsConfig, ctx: StepContext) -> dict[str, list[Option]]:
        return {
            "positional_encoding": model_design.auto_options(
                ctx, "embeddings", "positional_encoding", LABELS["positional"], emb=cfg
            ),
            "tie_embeddings": model_design.auto_options(
                ctx, "embeddings", "tie_embeddings", {"on": "On", "off": "Off"}, emb=cfg
            ),
        }

    def check(self, cfg: EmbeddingsConfig, ctx: StepContext) -> list[Finding]:
        out: list[Finding] = []
        positional = model_design.auto_choice(ctx, "embeddings", "positional_encoding", emb=cfg)
        if cfg.positional_encoding != "auto":
            positional = LABELS["positional"][cfg.positional_encoding]
        if cfg.d_model % 2 and positional in (LABELS["positional"]["sinusoidal"], LABELS["positional"]["rope"]):
            out.append(Finding(
                level="error",
                message="Sinusoidal and rotary encodings work on pairs of dimensions, so d_model must be even.",
                params=["d_model", "positional_encoding"],
                fix={"d_model": cfg.d_model + 1},
            ))
        if cfg.positional_encoding == "learned":
            out.append(Finding(
                level="info",
                message=f"Learned positions add {cfg.max_seq_len:,} × {cfg.d_model} = "
                f"{cfg.max_seq_len * cfg.d_model:,} parameters, and the model can never read beyond "
                f"{cfg.max_seq_len} tokens.",
                params=["positional_encoding"],
            ))
        if cfg.tie_embeddings == "off":
            vocab, _ = model_design.vocab_size(ctx)
            out.append(Finding(
                level="tip",
                message=f"Without tying, the output layer learns its own {vocab:,} × {cfg.d_model} table. Small "
                "models usually do better with tying.",
                params=["tie_embeddings"],
                fix={"tie_embeddings": "auto"},
            ))
        if cfg.max_seq_len > 1024:
            out.append(Finding(
                level="warning",
                message=f"A context of {cfg.max_seq_len:,} tokens makes every training step slow: attention "
                "compares every token with every other one. 256-512 is plenty for learning on a laptop.",
                params=["max_seq_len"],
                fix={"max_seq_len": 512},
            ))
        return out

    def derive(self, cfg: EmbeddingsConfig, ctx: StepContext) -> list[Metric]:
        vocab, real = model_design.vocab_size(ctx)
        out = [
            Metric(key="vocab", label="Vocabulary", value=vocab,
                   help="From the trained tokenizer." if real
                   else "As requested in the Tokenizer step (not trained yet)."),
            Metric(key="embedding_params", label="Token embedding parameters", value=vocab * cfg.d_model,
                   help="Vocabulary × d_model."),
        ]
        try:
            d = model_design.design(ctx, emb=cfg)
        except ValueError:
            return out
        out.append(Metric(key="params_total", label="Whole model", value=d.n_params,
                          help="All parameters, with the Architecture step's settings."))
        return out
