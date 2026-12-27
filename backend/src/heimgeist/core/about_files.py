"""What the files of a run are, and what the tensors in a weights file are: the texts of the inspector.

``internal`` names the files Heimgeist keeps only for its own bookkeeping (settings and timestamps of a step,
pointers, manifests); the explorer does not list them. ``about`` says in one line what a file is, with more
behind "?". ``tensor_role`` names a tensor of the transformer (core/model/transformer.py) and each of its
dimensions, so the value grid can say what its rows and columns are.
"""

from __future__ import annotations

import re
from pathlib import PurePosixPath
from typing import Any

# ==== which files are only bookkeeping ==============================================================

INTERNAL_NAMES = {
    "meta.json",  # a step's settings, inputs and timestamps: whether its output is up to date
    "version.json",  # which saved version the current model is
    "runs.jsonl",  # the record behind the comparison of earlier trainings
    "export.json",  # what the export step wrote last
}
INTERNAL_PATHS = {
    ("data", "dataset.json"),  # columns and split sizes, for the later steps
    ("data", "stats.json"),  # shown with the dataset itself
    ("tokenizer", "stats.json"),  # shown on the tokenizer's summary page
    ("architecture", "model.json"),  # shown on the architecture's summary page
    ("base", "stats.json"),
    ("base", "base.json"),  # which model the run starts from (shown in the project overview)
}


def internal(parts: tuple[str, ...]) -> bool:
    name = parts[-1]
    if "__pycache__" in parts or name.endswith(".pyc"):
        return True
    if "export" in parts:
        return name in INTERNAL_NAMES
    # tokenizer.json is the manifest that names the vocabulary file next to it (except in an export)
    return name in INTERNAL_NAMES or name == "tokenizer.json" or tuple(parts[-2:]) in INTERNAL_PATHS


# ==== what a file is ================================================================================

SPLIT = {
    "train": ("The training split: the records the model learns from, one JSON object per line, in random order.",
              "The records are shuffled when the dataset is prepared, so the files you uploaded are mixed throughout. "
              "Training also reads it in token windows in a shuffled order. The tokenizer was learned from it too."),
    "valid": ("The validation split: records kept apart to measure the loss during training.",
              "The model never learns from them, so their loss shows how well it does on text it has not seen. "
              "The best checkpoint is chosen by it."),
    "test": ("The test split: records kept apart for the final evaluation.",
             "Neither training nor the choice of the checkpoint looks at them."),
}

WEIGHTS_MORE = (
    "A PyTorch state dict, read with torch.load: tensor name → numbers. The names follow the modules of the "
    "network: tok_emb is the token embedding, blocks.i is layer i with its attention (attn: q, k, v, out) and "
    "its feed-forward network (ffn: up, gate, down), norm1/norm2 are its normalizations. A linear layer stores "
    "its weight as [outputs, inputs] and computes y = x · Wᵀ."
)


def about(parts: tuple[str, ...], kind: str | None = None) -> dict[str, str]:
    """{what: one line, more: the details} for a file of a run, by where it is."""
    name = parts[-1]
    stem = PurePosixPath(name).stem
    folder = parts[-2] if len(parts) > 1 else ""
    version = f"v{int(parts[1])}" if parts[0] == "versions" and len(parts) > 1 and parts[1].isdigit() else None

    if "export" in parts:
        if name.endswith(".zip"):
            return _a("The exported model as one zip file: weights, tokenizer and a small runtime.",
                      "Unpacked, it runs without Heimgeist: generate.py loads the weights and writes text.")
        return _a("Part of the exported model, which runs without Heimgeist.",
                  "The export holds the weights, the tokenizer and the Python code of the network (heimgeist_runtime).")
    if "original" in parts and name.endswith(".jsonl"):
        return _a("A sample of the text the starting model was trained on.",
                  "Evaluation measures the loss on it before and after this run: how much of what the model "
                  "knew it forgets.")
    if folder == "data" and stem in SPLIT:
        return _a(*SPLIT[stem])
    if name.endswith((".pt", ".pth")):
        if version:
            return _a(f"The weights of checkpoint {version}: every tensor of the network as it was saved.",
                      "Each finished training is saved as a version with its tokenizer and training log, so a later "
                      "run (annealing, SFT) can start from it. " + WEIGHTS_MORE)
        if folder == "architecture":
            return _a("The weights before training: the random starting values of every tensor, drawn with the seed.",
                      "Training starts from these numbers; compared with the trained model.pt they show what "
                      "training changed. " + WEIGHTS_MORE)
        if folder == "base":
            return _a("The weights this run starts from: a copy of the chosen checkpoint.",
                      "Training continues from them instead of from random numbers. " + WEIGHTS_MORE)
        return _a("The trained weights: every tensor of the network after the last training.", WEIGHTS_MORE)
    if kind == "tokenizer" or (folder in ("tokenizer", "base") and name.endswith(".json") and name != "stats.json"):
        whose = (f"the tokenizer saved with checkpoint {version}" if version
                 else "the starting model's tokenizer, kept so the token ids stay the same" if folder == "base"
                 else "the tokenizer learned from the training split")
        return _a(f"The vocabulary of {whose}.",
                  "Text is cut into tokens and the model only sees their ids: row i of the embedding matrix belongs "
                  "to token i. Byte BPE starts from the 256 bytes and learns merges, each time joining the pair of "
                  "tokens that occurs most often into a new token, until the vocabulary is full; encoding applies "
                  "the merges in the order they were learned.")
    if name == "model.json":
        return _a("The architecture: the sizes and kinds of layers the network is built from.",
                  "Each automatic choice is listed with its reason. The weights files hold tensors of exactly "
                  "these sizes.")
    if name == "training.json":
        return _a(f"The training log{' of checkpoint ' + version if version else ''}: settings, and the loss "
                  "measured along the way.",
                  "history holds the training loss per step and the validation loss at each measurement; "
                  "train_config the settings actually used, model_config the network.")
    step = parts[1] if parts[0] == "artifacts" and len(parts) > 2 else None
    return _a(f"Written by the {step} step." if step else "Written by Heimgeist for this run.", "")


def _a(what: str, more: str) -> dict[str, str]:
    return {"what": what, "more": more}


# ==== what a tensor is ==============================================================================

EMB = "embedding dimension"
LAYER = re.compile(r"^blocks\.(\d+)\.(.+)$")

# module → (short role, its name in a sentence, what it does, its output dimension, its input dimension);
# a dimension is (name, how its entries are labelled)
LINEAR: dict[str, tuple[str, str, str, tuple[str, str | None], tuple[str, str | None]]] = {
    "attn.q": ("attention · query", "query projection of the attention",
               "turns each position's vector into its queries: what the position looks for",
               ("query feature", "head"), (EMB, None)),
    "attn.k": ("attention · key", "key projection of the attention",
               "turns each position's vector into its keys: what the position can be found by",
               ("key feature", "head"), (EMB, None)),
    "attn.v": ("attention · value", "value projection of the attention",
               "turns each position's vector into its values: what it passes on when attended to",
               ("value feature", "head"), (EMB, None)),
    "attn.out": ("attention · output", "output projection of the attention",
                 "mixes the results of all heads back into one vector of the embedding size",
                 (EMB, None), ("head feature", "head")),
    "ffn.up": ("feed-forward · up", "up projection of the feed-forward network",
               "widens each vector to the hidden units", ("hidden unit", None), (EMB, None)),
    "ffn.gate": ("feed-forward · gate", "gate of the feed-forward network (SwiGLU)",
                 "decides how much of each hidden unit passes: the SiLU of its output multiplies the up projection",
                 ("hidden unit", None), (EMB, None)),
    "ffn.down": ("feed-forward · down", "down projection of the feed-forward network",
                 "brings the hidden units back to the embedding size; the result is added to the residual stream",
                 (EMB, None), ("hidden unit", None)),
    "head": ("output layer", "output layer", "scores every token of the vocabulary as the next token",
             ("token", "token"), (EMB, None)),
}


def _dim(name: str, labels: str | None = None) -> dict[str, Any]:
    return {"name": name, "labels": labels}


def tensor_role(name: str, shape: list[int], cfg: dict[str, Any]) -> dict[str, Any]:
    """{role: short name, what: one sentence, dims: [{name, labels}]} for a tensor of the transformer.

    ``labels`` says how the entries of a dimension can be named: "token" (by the vocabulary) or "head"
    (h2·5 = head 2, feature 5)."""
    n = len(shape)
    m = LAYER.match(name)
    layer, rest = (int(m[1]), m[2]) if m else (None, name)
    where = f"layer {layer}" if layer is not None else "the model"
    fallback = {"role": "", "what": "", "dims": [_dim(f"dimension {i}") for i in range(n)]}

    if rest == "tok_emb" and n == 2:
        tied = cfg.get("tie_embeddings")
        return {"role": "token embedding", "what": "Row i is the vector of token i, the input the model starts from"
                + (". The same matrix also scores every token as the next one (tied embeddings)." if tied else "."),
                "dims": [_dim("token", "token"), _dim(EMB)]}
    if rest == "pos_emb" and n == 2:
        return {"role": "position embedding", "what": "Row p is added to the vector of the token at position p.",
                "dims": [_dim("position"), _dim(EMB)]}
    norm = re.fullmatch(r"(norm1|norm2|final_norm)\.(weight|bias)", rest)
    if norm and n == 1:
        pre = cfg.get("norm_position", "pre") != "post"
        at = {"norm1": "before attention" if pre else "after attention",
              "norm2": "before the feed-forward network" if pre else "after the feed-forward network",
              "final_norm": "after the last layer"}[norm[1]]
        part = "scale" if norm[2] == "weight" else "shift"
        place = f"in {where}" if layer is not None else ", before the output layer,"
        verb, by = ("multiplies", "factor") if part == "scale" else ("shifts", "amount")
        return {"role": f"normalization {at} · {part}",
                "what": f"The normalization {at} {place} brings each vector to a standard size, then {verb} each "
                        f"embedding dimension by a learned {by}; this tensor holds these {by}s.".replace(" ,", ","),
                "dims": [_dim(EMB)]}
    lora = re.fullmatch(r"(.+)\.(a|b)", rest)
    module, param = (lora[1], lora[2]) if lora and lora[1] in LINEAR else (None, None)
    if module is None:
        lin = re.fullmatch(r"(.+?)(?:\.base)?\.(weight|bias)", rest)
        if not lin or lin[1] not in LINEAR:
            return fallback
        module, param = lin[1], lin[2]
    role, title, does, out_dim, in_dim = LINEAR[module]
    text = f"The {title} {'in ' + where if layer is not None else ''} {does}.".replace("  ", " ")
    if param == "weight" and n == 2:
        return {"role": role, "what": text + " Stored as [outputs, inputs]; the layer computes y = x · Wᵀ.",
                "dims": [_dim(*out_dim), _dim(*in_dim)]}
    if param == "bias" and n == 1:
        return {"role": f"{role} · bias", "what": text + " The bias is added to each output.", "dims": [_dim(*out_dim)]}
    if param == "a" and n == 2:
        return {"role": f"{role} · LoRA A", "what": text + " LoRA A projects the input onto r learned directions; "
                "the layer adds scale · x · Aᵀ · Bᵀ to its frozen weight.",
                "dims": [_dim("LoRA direction"), _dim(*in_dim)]}
    if param == "b" and n == 2:
        return {"role": f"{role} · LoRA B", "what": text + " LoRA B turns the r directions into the layer's outputs.",
                "dims": [_dim(*out_dim), _dim("LoRA direction")]}
    return fallback
