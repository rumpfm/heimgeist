"""The code that goes into an exported package, so the model runs without Heimgeist (only PyTorch).

The package holds a copy of the model and tokenizer source (``transformer.py``, ``tokenizer.py``,
``text.py``) with its imports made relative, plus the small loader and command-line script below.
"""

from __future__ import annotations

import inspect
import re
from pathlib import Path

from heimgeist.core.model import transformer
from heimgeist.core.tokenizers import model as tokenizer_model
from heimgeist.core.tokenizers import text as tokenizer_text

RUNTIME_PACKAGE = "heimgeist_runtime"

_IMPORTS = {
    "heimgeist.core.tokenizers.text": ".text",
    "heimgeist.core.tokenizers.model": ".tokenizer",
    "heimgeist.core.model.transformer": ".transformer",
}


def runtime_sources() -> dict[str, str]:
    """File name -> source of the runtime package, with heimgeist imports rewritten to relative ones."""
    files = {
        "transformer.py": inspect.getsource(transformer),
        "tokenizer.py": inspect.getsource(tokenizer_model),
        "text.py": inspect.getsource(tokenizer_text),
        "__init__.py": RUNTIME_INIT,
    }
    out = {}
    for name, src in files.items():
        for absolute, relative in _IMPORTS.items():
            src = src.replace(f"from {absolute} import", f"from {relative} import")
        if re.search(r"^\s*(from|import) heimgeist\b", src, flags=re.M):
            raise RuntimeError(f"{name} still imports heimgeist; the package would not run on its own.")
        out[name] = src
    return out


def write_runtime(folder: Path) -> None:
    pkg = folder / RUNTIME_PACKAGE
    pkg.mkdir(parents=True, exist_ok=True)
    for name, src in runtime_sources().items():
        (pkg / name).write_text(src, encoding="utf-8")
    (folder / "generate.py").write_text(GENERATE_PY, encoding="utf-8")


RUNTIME_INIT = '''"""Run a language model trained with Heimgeist. Needs only PyTorch.

    from heimgeist_runtime import load
    model = load("path/to/this/folder")
    print(model.generate("Once upon a time", max_tokens=100))
    for piece in model.stream("Once upon a time"):
        print(piece, end="", flush=True)

A model trained on questions and answers (config.json: "conversation": true) is asked instead:

    print(model.ask("Write a function that adds two numbers."))
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import torch

from .tokenizer import ASSISTANT, END, EOS, USER, Tokenizer
from .transformer import ModelConfig, Transformer

__all__ = ["Model", "load"]


class Model:
    def __init__(self, folder: str | Path):
        folder = Path(folder)
        self.info = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        self.config = ModelConfig(**self.info["model"])
        self.tokenizer = Tokenizer.load(folder / "tokenizer.json")
        self.net = Transformer(self.config)
        state = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
        self.net.load_state_dict({k: v.float() for k, v in state.items()})
        self.net.eval()
        self.eos = self.tokenizer.ids[EOS]
        self.conversation = bool(self.info.get("conversation"))  # trained on questions and answers
        # How the model writes unless told otherwise: chosen when the package was made.
        self.decoding = {"temperature": 0.8, "top_p": 0.9, "top_k": 0, **self.info.get("decoding", {})}

    def _decode(self, ids: list[int]) -> str:
        """Decode, showing the end-of-text token as a line break."""
        parts, current = [], []
        for i in ids:
            if i == self.eos:
                parts.append(current)
                current = []
            else:
                current.append(i)
        parts.append(current)
        return "\\n".join(self.tokenizer.decode(p) for p in parts)

    def stream(self, prompt: str, max_tokens: int = 200, temperature: float | None = None,
               top_p: float | None = None, top_k: int | None = None, seed: int | None = None,
               stop_at_end: bool = True) -> Iterator[str]:
        """Yield the continuation of the prompt piece by piece.

        temperature 0 always takes the most likely token; higher values make the text more varied.
        top_p / top_k limit sampling to the most likely tokens (1.0 / 0 switch the limit off).
        stop_at_end stops where the model ends the text, as texts in its training data ended.
        Settings left out use the package's own (config.json, "decoding").
        """
        ids = [self.eos, *self.tokenizer.encode(prompt)]
        yield from self._write(ids, 1, self.eos if stop_at_end else None, max_tokens, temperature, top_p, top_k,
                               seed)

    def generate(self, prompt: str, **options) -> str:
        """The continuation of the prompt as one string (options as for stream)."""
        return "".join(self.stream(prompt, **options))

    def ask_stream(self, question: str, max_tokens: int = 200, temperature: float | None = None,
                   top_p: float | None = None, top_k: int | None = None, seed: int | None = None,
                   history: list[tuple[str, str]] | None = None) -> Iterator[str]:
        """Yield the answer to a question piece by piece, for a model trained on questions and answers.

        The question is written as in training, <|user|> question <|end|> <|assistant|>, and the answer ends
        where the model writes <|end|>. history holds the earlier turns of a conversation as (question, answer)
        pairs; they go in front, as in training, and the earliest are left out once they no longer fit into the
        model's context.
        """
        t = self.tokenizer

        def turn(q: str, a: str | None = None) -> list[int]:
            ids = [t.ids[USER], *t.encode(q), t.ids[END], t.ids[ASSISTANT]]
            return ids if a is None else [*ids, *t.encode(a), t.ids[END]]

        earlier = [turn(q, a) for q, a in (history or [])]
        budget = self.config.max_seq_len - 1 - min(max_tokens, self.config.max_seq_len // 2)
        while earlier and sum(map(len, earlier)) + len(turn(question)) > budget:
            earlier.pop(0)
        ids = [self.eos, *(i for e in earlier for i in e), *turn(question)]
        yield from self._write(ids, len(ids), t.ids[END], max_tokens, temperature, top_p, top_k, seed)

    def ask(self, question: str, **options) -> str:
        """The answer to a question as one string (options as for ask_stream)."""
        return "".join(self.ask_stream(question, **options))

    def _write(self, ids: list[int], shown_from: int, stop_id: int | None, max_tokens: int,
               temperature: float | None, top_p: float | None, top_k: int | None, seed: int | None
               ) -> Iterator[str]:
        """Add tokens to ``ids`` and yield the new text; the text from ``shown_from`` on counts as written."""
        temperature = self.decoding["temperature"] if temperature is None else temperature
        top_p = self.decoding["top_p"] if top_p is None else top_p
        top_k = self.decoding["top_k"] if top_k is None else top_k
        gen = torch.Generator()
        if seed is None:
            gen.seed()
        else:
            gen.manual_seed(seed)
        shown = self._decode(ids[shown_from:])
        with torch.no_grad():
            for _ in range(max_tokens):
                logits, _ = self.net(torch.tensor([ids[-self.config.max_seq_len :]]))
                probs = _sampling_probs(logits[0, -1], temperature, top_p, top_k)
                nxt = int(probs.argmax()) if temperature <= 0 else int(torch.multinomial(probs, 1, generator=gen))
                if nxt == stop_id:
                    return
                ids.append(nxt)
                text = self._decode(ids[shown_from:])
                if text.startswith(shown) and len(text) > len(shown):
                    yield text[len(shown) :]
                shown = text


def _sampling_probs(logits: torch.Tensor, temperature: float, top_p: float, top_k: int) -> torch.Tensor:
    if temperature <= 0:
        out = torch.zeros_like(logits)
        out[int(logits.argmax())] = 1.0
        return out
    probs = torch.softmax(logits / temperature, dim=-1)
    if top_k > 0:
        cut = torch.topk(probs, min(top_k, probs.numel())).values[-1]
        probs = torch.where(probs >= cut, probs, torch.zeros_like(probs))
    if 0 < top_p < 1:
        sorted_p, order = torch.sort(probs, descending=True)
        keep = (torch.cumsum(sorted_p, 0) - sorted_p) < top_p * sorted_p.sum()
        mask = torch.zeros_like(probs, dtype=torch.bool)
        mask[order[keep]] = True
        probs = probs * mask
    return probs / probs.sum()


def load(folder: str | Path = ".") -> Model:
    return Model(folder)
'''

GENERATE_PY = '''"""Let the model continue a text, or answer a question if it was trained on questions and answers.

    python generate.py "Once upon a time"
    python generate.py "Once upon a time" --tokens 300 --temperature 1.0 --seed 1
    python generate.py "Write a function that adds two numbers."     (a model trained on questions: answers)
    python generate.py "def add(a, b):" --continue                    (continues the text instead)
"""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from heimgeist_runtime import load  # noqa: E402


def main() -> None:
    config = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
    defaults = {"temperature": 0.8, "top_p": 0.9, "top_k": 0, **config.get("decoding", {})}
    parser = argparse.ArgumentParser(description="Continue a text, or answer a question, with the model in this "
                                     "folder.")
    parser.add_argument("prompt", nargs="?", default="", help="The text to continue (empty: start a new text), or "
                        "the question to answer.")
    parser.add_argument("--tokens", type=int, default=200, help="At most this many new tokens.")
    parser.add_argument("--temperature", type=float, default=defaults["temperature"],
                        help="0: always the most likely token.")
    parser.add_argument("--top-p", type=float, default=defaults["top_p"], help="Sample among the tokens that make "
                        "up this share of the probability (1: all).")
    parser.add_argument("--top-k", type=int, default=defaults["top_k"],
                        help="Sample among this many most likely tokens (0: all).")
    parser.add_argument("--seed", type=int, default=None, help="Fix the random choices to repeat a result.")
    parser.add_argument("--no-stop", action="store_true", help="Keep writing past the end of a text.")
    parser.add_argument("--continue", dest="continue_text", action="store_true",
                        help="Continue the text, also for a model trained on questions and answers.")
    parser.add_argument("--chat", action="store_true", help="Talk with a model trained on questions and answers: "
                        "each question is asked with the conversation so far. An empty line ends it.")
    args = parser.parse_args()

    model = load(HERE)
    options = {"max_tokens": args.tokens, "temperature": args.temperature, "top_p": args.top_p,
               "top_k": args.top_k, "seed": args.seed}
    if args.chat:
        if not model.conversation:
            parser.error("--chat needs a model trained on questions and answers.")
        history: list[tuple[str, str]] = []
        question = args.prompt
        while True:
            if not question:
                try:
                    question = input("> ").strip()
                except EOFError:
                    return
                if not question:
                    return
            answer = ""
            for piece in model.ask_stream(question, history=history, **options):
                answer += piece
                print(piece, end="", flush=True)
            print()
            history.append((question, answer))
            question = ""
    if model.conversation and not args.continue_text:
        pieces = model.ask_stream(args.prompt, **options)
    else:
        print(args.prompt, end="", flush=True)
        pieces = model.stream(args.prompt, stop_at_end=not args.no_stop, **options)
    for piece in pieces:
        print(piece, end="", flush=True)
    print()


if __name__ == "__main__":
    main()
'''


def readme(name: str, n_params: int, info: dict) -> str:
    cfg = info["model"]
    scores = info.get("evaluation")
    origin = info.get("fine_tuned_from")
    origin_line = (f"- Fine-tuned from “{origin['name']}” ({origin['method']} fine-tuning)\n") if origin else ""
    if info.get("conversation"):
        kind = ("It was trained on questions and answers: ask it something and it answers, then\nstops. It is "
                "a small model, so check what it writes.")
        use = ('python generate.py "Your question"\npython generate.py "Your question" --tokens 300 --seed 1\n'
               'python generate.py --chat\npython generate.py "The start of a text" --continue')
        call = ('print(model.ask("Your question", max_tokens=200))\n'
                'print(model.ask("And a follow-up", history=[("Your question", "Its answer")]))')
    else:
        kind = "It continues text in the style of its\ntraining data; it is not a chat assistant."
        use = 'python generate.py "Your text"\npython generate.py "Your text" --tokens 300 --temperature 1.0 --seed 1'
        call = 'print(model.generate("Your text", max_tokens=100))'
    score_line = (f"- Measured on new text: loss {scores['loss']:.3f}, perplexity {scores['perplexity']:.1f}, "
                  f"{scores['bits_per_char']:.3f} bits per character\n") if scores else ""
    return f"""# {name}

A small language model trained from scratch with Heimgeist. {kind}

- {n_params:,} parameters: {cfg['n_layers']} layers, {cfg['n_heads']} attention heads,
  {cfg['d_model']} numbers per token
- Context: up to {cfg['max_seq_len']} tokens; vocabulary of {cfg['vocab_size']:,} tokens
{origin_line}{score_line}
## Files

- `model.pt`: the weights (a PyTorch state dict)
- `config.json`: the model's settings and how it was made
- `tokenizer.json`: the tokenizer that turns text into token ids and back
- `heimgeist_runtime/`: the code that runs the model (needs only PyTorch)
- `generate.py`: run the model from the command line

## Use it

Install PyTorch (`pip install torch`), then:

```
{use}
```

From Python:

```python
import sys
sys.path.insert(0, "path/to/this/folder")
from heimgeist_runtime import load

model = load("path/to/this/folder")
{call}
```
"""
