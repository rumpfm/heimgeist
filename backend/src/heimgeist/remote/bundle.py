"""A training run as files: what the trainer needs, and what it hands back.

The app writes ``spec.json`` and puts the files it names next to it in the provider's storage; the worker trains
from them with ``run_bundle`` and writes its results to an output folder that the app reads back:

    status.json      the history so far and a message, rewritten every few seconds
    checkpoint.pt    the full training state, every few minutes and when stopped (checkpoint.json: its step)
    snapshots/N.pt   the model after an epoch ended at step N (N.json: the history then)
    model.pt         the finished model (LoRA folded in), history.json its history
    done.json        how it ended: finished, stopped, diverged or failed (with the error)
    stop             written by the app: stop at the next step and keep the model

The helpers that build the model and its samples are the same for training here and there.
"""

from __future__ import annotations

import copy
import json
import os
import time
import traceback
from collections.abc import Callable
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from heimgeist.core.model.lora import apply_lora, freeze_lower, merge_lora
from heimgeist.core.model.transformer import ModelConfig, Transformer
from heimgeist.core.tokenfile import TokenFile, open_encoded
from heimgeist.core.tokenizers.model import END, Tokenizer
from heimgeist.core.training import History, TokenStream, TrainConfig, train

SPEC = "spec.json"
STATUS, DONE, STOP = "status.json", "done.json", "stop"
CHECKPOINT, CHECKPOINT_INFO = "checkpoint.pt", "checkpoint.json"
MODEL, HISTORY, SNAPSHOTS = "model.pt", "history.json", "snapshots"
SPEC_VERSION = 1
SAMPLE_NEW_TOKENS = 60
SAMPLE_TEMPERATURE = 0.8
STOP_CHECK_SECONDS = 3.0


# ==== shared by training here and on a worker ===========================================================


def stream_of(tf: TokenFile) -> TokenStream | None:
    """A split's tokens for training; conversations start their windows at a record."""
    return TokenStream(tf.ids, tf.mask, tf.lengths if tf.mask is not None else None) if len(tf.ids) else None


def build_model(mc: ModelConfig, start: Path, finetune: dict[str, Any] | None) -> tuple[Transformer, int, int]:
    """The model with its starting weights, prepared for the fine-tuning method. Returns it with the number of
    parameters that learn and of all parameters."""
    model = Transformer(mc)
    model.load_state_dict(torch.load(start, map_location="cpu", weights_only=True))
    total = sum(q.numel() for q in model.parameters())
    trainable = total
    if finetune is not None:
        if finetune["method"] == "freeze":
            trainable = freeze_lower(model, finetune["freeze_layers"])
        elif finetune["method"] == "lora":
            trainable = apply_lora(model, finetune["lora_rank"], feed_forward=finetune["lora_feed_forward"])
    return model, trainable, total


def plain_state(model: Transformer, lora: bool) -> dict[str, torch.Tensor]:
    """The weights on the CPU as the plain architecture: LoRA folded in (on a copy, training goes on)."""
    if lora:
        plain = copy.deepcopy(model).to("cpu")
        merge_lora(plain)
        return plain.state_dict()
    return {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}


def make_sample(tok: Tokenizer, prompt_ids: list[int], conversation: bool) -> Callable[[Transformer], dict[str, str]]:
    """What the model writes after the sample prompt, at each measurement."""
    from heimgeist.steps.architecture import split_sample

    def sample(m: Transformer) -> dict[str, str]:
        device = next(m.parameters()).device
        m.eval()
        out = m.generate(torch.tensor([prompt_ids], device=device), SAMPLE_NEW_TOKENS,
                         temperature=SAMPLE_TEMPERATURE)[0].tolist()
        m.train()
        if conversation and tok.ids[END] in out[len(prompt_ids):]:  # the answer ends at its <|end|>
            out = out[: out.index(tok.ids[END], len(prompt_ids))]
        return split_sample(tok, prompt_ids, out)

    return sample


def write_json(path: Path, data: Any) -> None:
    """Whole or not at all: a reader never sees half a file."""
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps(data, ensure_ascii=False))
    os.replace(tmp, path)


def save_tensors(path: Path, state: Any) -> None:
    tmp = path.with_name(path.name + ".part")
    torch.save(state, tmp)
    os.replace(tmp, path)


# ==== the spec ============================================================================================


def make_spec(*, run_id: str, train_config: TrainConfig, model_config: ModelConfig,
              finetune: dict[str, Any] | None, prompt_ids: list[int], conversation: bool, snapshot_every: int,
              snapshot_seconds: float, files: dict[str, str | None]) -> dict[str, Any]:
    """``files``: train, valid, replay (token files), start, tokenizer, checkpoint, as paths from the storage's
    root. A token file brings its .npz (and .mask) under the same name."""
    return {
        "version": SPEC_VERSION, "run_id": run_id, "train_config": train_config.to_json(),
        "model_config": model_config.to_json(), "finetune": finetune, "prompt_ids": prompt_ids,
        "conversation": conversation, "snapshot_every": snapshot_every, "snapshot_seconds": snapshot_seconds,
        "files": files,
    }


def token_files(bin_path: Path) -> list[Path]:
    """A token file and the files that belong to it."""
    return [p for p in (bin_path, bin_path.with_suffix(".npz"), bin_path.with_suffix(".mask")) if p.is_file()]


# ==== training from a bundle (the worker) =================================================================


def run_bundle(root: Path, spec_path: Path, out: Path, should_stop: Callable[[], bool] = lambda: False,
               log: Callable[[str], None] = print, device: str | None = None) -> str:
    """Train as the spec says; files are read from ``root``, results written to ``out``. Returns how it ended.
    ``device`` replaces the spec's (e.g. cpu, to try a worker on a machine without a GPU)."""
    out.mkdir(parents=True, exist_ok=True)
    (out / DONE).unlink(missing_ok=True)
    started = time.time()
    state = {"message": "Getting ready…", "history": None}

    def status(message: str, h: History | None = None, **extra: Any) -> None:
        state["message"] = message
        if h is not None:
            state["history"] = h.to_json()
        write_json(out / STATUS, {"message": message, "history": state["history"], "updated": time.time(),
                                  "started": started, **extra})

    last_check, stopped = [0.0], [False]

    def stop_asked() -> bool:
        if stopped[0]:
            return True
        now = time.monotonic()
        if now - last_check[0] >= STOP_CHECK_SECONDS:
            last_check[0] = now
            stopped[0] = (out / STOP).exists() or should_stop()
        return stopped[0]

    try:
        spec = json.loads(spec_path.read_text())
        if spec.get("version") != SPEC_VERSION:
            raise ValueError(f"This worker reads bundles of version {SPEC_VERSION}, not {spec.get('version')}: "
                             "the app and the worker image differ.")
        files = spec["files"]
        tc = TrainConfig(**{**spec["train_config"], **({"device": device} if device else {})})
        if tc.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("This machine has no CUDA GPU that PyTorch can use.")
        mc = ModelConfig(**spec["model_config"])
        ft = spec.get("finetune")
        status("Reading the data…")
        tok = Tokenizer.load(root / files["tokenizer"])
        train_stream = stream_of(open_encoded(root / files["train"]))
        if train_stream is None:
            raise ValueError("There is no training text in the bundle.")
        valid_stream = stream_of(open_encoded(root / files["valid"])) if files.get("valid") else None
        replay = stream_of(open_encoded(root / files["replay"])) if files.get("replay") else None
        model, _, _ = build_model(mc, root / files["start"], ft)
        lora = bool(ft and ft["method"] == "lora")
        resume = None
        if files.get("checkpoint"):
            status("Loading the checkpoint…")
            resume = torch.load(root / files["checkpoint"], map_location="cpu", weights_only=True)

        def on_progress(h: History, message: str) -> None:
            status(message, h)

        def checkpoint(st: dict[str, Any]) -> None:
            save_tensors(out / CHECKPOINT, st)
            write_json(out / CHECKPOINT_INFO, {"step": st["history"]["steps_done"], "steps": tc.steps,
                                               "saved_at": datetime.now(UTC).isoformat()})

        def snapshot(m: Transformer, h: History) -> None:
            (out / SNAPSHOTS).mkdir(exist_ok=True)
            save_tensors(out / SNAPSHOTS / f"{h.steps_done}.pt", plain_state(m, lora))
            write_json(out / SNAPSHOTS / f"{h.steps_done}.json", h.to_json())

        log(f"Training {tc.steps:,} steps on {tc.device}")
        h = train(model, train_stream, valid_stream or train_stream, tc, on_progress=on_progress,
                  sample=make_sample(tok, spec["prompt_ids"], spec["conversation"]), should_stop=stop_asked,
                  replay_stream=replay, checkpoint=checkpoint, resume=resume, snapshot=snapshot,
                  snapshot_every=spec["snapshot_every"], snapshot_seconds=spec["snapshot_seconds"],
                  run_id=spec["run_id"])
        if h.diverged:
            outcome = "diverged"
        else:
            status("Saving the model…", h)
            model.to("cpu")
            if lora:
                merge_lora(model)
            save_tensors(out / MODEL, model.state_dict())
            outcome = "stopped" if h.stopped_early else "finished"
        write_json(out / HISTORY, h.to_json())
        status({"finished": "Finished", "stopped": "Stopped", "diverged": "Diverged"}[outcome], h)
        write_json(out / DONE, {"status": outcome, "at": time.time()})
        return outcome
    except Exception as exc:
        traceback.print_exc()
        message = str(exc) or exc.__class__.__name__
        status(f"Failed: {message}")
        write_json(out / DONE, {"status": "failed", "error": message, "at": time.time()})
        return "failed"


def history_of(data: dict[str, Any] | None) -> History | None:
    if not data:
        return None
    known = set(asdict(History()).keys())
    return History(**{k: v for k, v in data.items() if k in known})
