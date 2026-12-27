"""The chat window: talk to any saved checkpoint of any project.

``checkpoints`` lists every saved version of every run (``versions/<id>/`` holds the weights, the tokenizer
and the training log, so each one can be loaded on its own). ``reply`` writes the model's answer token by
token:

- in **chat** mode the conversation is written as in SFT training, ``<|user|> question <|assistant|>`` per
  turn, and the answer ends at ``<|end|>``; the earliest turns are left out once it no longer fits the context;
- in **complete** mode the model simply continues the text of the last message, as a pre-trained model does.

Sampling: greedy takes the most likely token; temperature samples from all tokens, sharpened or flattened by
the temperature; top-k samples among the k most likely; top-p among the fewest tokens whose probabilities
add up to p.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from heimgeist.core import lineage, versions
from heimgeist.core.conversation import fit_conversation, supports
from heimgeist.core.evaluate import stream_tokens
from heimgeist.core.project import PHASE_NAMES, ProjectStore
from heimgeist.core.tokenizers.model import END, EOS
from heimgeist.steps.architecture import decode_texts
from heimgeist.steps.load import cached_tokenizer, file_mtime, load_trained_model

MAX_NEW_TOKENS = 1000


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=20_000)


class ChatRequest(BaseModel):
    run: str
    version: str
    messages: list[Message] = Field(min_length=1, max_length=200)
    mode: Literal["chat", "complete"] = "chat"
    sampling: Literal["greedy", "temperature", "top_k", "top_p"] = "top_p"
    temperature: float = Field(0.8, ge=0.0, le=3.0)
    top_k: int = Field(40, ge=1, le=1000)
    top_p: float = Field(0.9, gt=0.0, le=1.0)
    max_tokens: int = Field(300, ge=1, le=MAX_NEW_TOKENS)
    seed: int | None = None


def _training(vdir: Path) -> dict[str, Any]:
    try:
        return json.loads((vdir / "training.json").read_text())
    except (OSError, ValueError):
        return {}


def checkpoints(store: ProjectStore) -> list[dict[str, Any]]:
    """Every saved checkpoint, by project and run, newest run first within a project."""
    out = []
    for u in store.umbrellas():
        for run in sorted(store.runs(u.id), key=lambda r: r.created_at):
            d = store.root / run.id
            for e in versions.listing(d):
                vdir = versions.version_dir(d, e["id"])
                if not (vdir / "model.pt").is_file():
                    continue
                t = _training(vdir)
                cfg = t.get("model_config") or {}
                out.append({
                    "project": u.id, "project_name": u.name, "run": run.id, "run_name": run.name,
                    "phase": run.phase, "phase_name": PHASE_NAMES.get(run.phase or "", ""),
                    "version": e["id"], "number": e["number"], "label": versions.label(e),
                    "trained_at": e.get("trained_at"), "valid_loss": e.get("valid_loss"),
                    "conversation": bool(t.get("conversation")), "context": cfg.get("max_seq_len"),
                    "params": (lineage.model_summary(vdir) or {}).get("params"),
                })
    return out


def reply(store: ProjectStore, req: ChatRequest) -> Iterator[dict[str, Any]]:
    """The answer to the last message, as {start} then {text} pieces then {done}."""
    d = store.root / req.run
    try:
        vdir = versions.version_dir(d, req.version)
    except versions.VersionNotFound:
        raise ValueError("This checkpoint does not exist any more.") from None
    if not (vdir / "model.pt").is_file():
        raise ValueError("This checkpoint has no weights any more.")
    model = load_trained_model(vdir)
    tok_dir = vdir / "tokenizer"
    tok = cached_tokenizer(str(tok_dir), file_mtime(tok_dir))
    if len(tok.vocab) != model.cfg.vocab_size:
        raise ValueError("The tokenizer saved with this checkpoint does not fit its weights.")
    if req.messages[-1].role != "user":
        raise ValueError("The last message must be yours.")
    eos = tok.ids[EOS]
    context = model.cfg.max_seq_len
    n_new = min(req.max_tokens, context - 1)
    dropped = 0
    if req.mode == "chat":
        if not supports(tok):
            raise ValueError("This model's tokenizer has no conversation markers: use Complete mode.")
        history, pairs, question = req.messages[:-1], [], req.messages[-1].content
        for i in range(0, len(history) - 1, 2):
            if history[i].role == "user" and history[i + 1].role == "assistant":
                pairs.append((history[i].content, history[i + 1].content))
        asked, dropped = fit_conversation(tok, pairs, question, context - 1 - min(n_new, context // 2))
        prompt = [eos, *asked]
        stop_id = tok.ids[END]
    else:
        text = req.messages[-1].content
        prompt = [eos, *tok.encode(text)]
        stop_id = eos
    start = time.perf_counter()
    generated: list[int] = []
    shown = ""
    yield {"start": True, "prompt_tokens": len(prompt) - 1, "dropped_turns": dropped, "context": context}
    sampling = "greedy" if req.temperature == 0 else req.sampling  # temperature 0: always the most likely token
    for i in stream_tokens(model, prompt, n_new, sampling, temperature=req.temperature or 1.0, top_k=req.top_k,
                           top_p=req.top_p, seed=req.seed, stop_id=stop_id):
        generated.append(i)
        text = decode_texts(tok, generated)
        if text.startswith(shown) and len(text) > len(shown):
            yield {"text": text[len(shown):]}
            shown = text
    seconds = time.perf_counter() - start
    yield {"done": True, "tokens": len(generated), "seconds": round(seconds, 3),
           "reason": "length" if len(generated) >= n_new else "end"}
