"""Export: one saved checkpoint packed with the code to run it, as a zip that works anywhere PyTorch runs.

The package is built in a temporary folder, tested there in a fresh Python without Heimgeist on its path,
then zipped into the Downloads folder. Nothing stays in the run.
"""

from __future__ import annotations

import json
import math
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import torch
from pydantic import BaseModel, Field

from heimgeist.core import versions
from heimgeist.core.export_runtime import readme, write_runtime
from heimgeist.steps.model_source import base_info

SMOKE_TIMEOUT = 180
NAME_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,59}$"


class ExportRequest(BaseModel):
    name: str = Field("my-model", pattern=NAME_PATTERN)
    strategy: Literal["greedy", "temperature", "top_k", "top_p"] = "top_p"
    temperature: float = Field(0.8, ge=0.05, le=2.0)
    top_k: int = Field(40, ge=1, le=1000)
    top_p: float = Field(0.9, ge=0.05, le=1.0)
    precision: Literal["auto", "float32", "float16"] = "auto"


def decoding(req: ExportRequest) -> dict[str, float | int]:
    """The chosen strategy as the three numbers the package's runtime understands."""
    if req.strategy == "greedy":
        return {"temperature": 0.0, "top_p": 1.0, "top_k": 0}
    return {"temperature": req.temperature, "top_p": req.top_p if req.strategy == "top_p" else 1.0,
            "top_k": req.top_k if req.strategy == "top_k" else 0}


def as_trained(training: dict[str, Any]) -> str:
    """16-bit storage for a model trained in 16-bit, 32-bit otherwise."""
    return "float32" if (training.get("train_config") or {}).get("precision", "fp32") == "fp32" else "float16"


def default_name(text: str) -> str:
    """A package name made from a run's name: letters, digits, dots, dashes and underscores."""
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-._")[:60]
    return name if re.match(NAME_PATTERN, name) else "my-model"


def _first_tokenizer(tok_dir: Path) -> Path:
    manifest = json.loads((tok_dir / versions.MANIFEST).read_text())
    return tok_dir / next(iter(manifest["tokenizers"].values()))["file"]


def _target(name: str) -> Path:
    """A free file name for the zip in the Downloads folder (the home folder without one)."""
    folder = Path.home() / "Downloads"
    if not folder.is_dir():
        folder = Path.home()
    target, n = folder / f"{name}.zip", 1
    while target.exists():
        n += 1
        target = folder / f"{name} ({n}).zip"
    return target


def build(run_dir: Path, vid: str, req: ExportRequest) -> dict[str, Any]:
    """Pack checkpoint ``vid`` of a run, test it on its own and save the zip; returns where and what."""
    vdir = versions.version_dir(run_dir, vid)
    entry = json.loads((vdir / "version.json").read_text())
    if not (vdir / "model.pt").is_file():
        raise ValueError("This checkpoint has no weights any more.")
    training = json.loads((vdir / "training.json").read_text())
    with tempfile.TemporaryDirectory(prefix="heimgeist-export-") as tmp:
        folder = Path(tmp) / req.name
        folder.mkdir()
        state = torch.load(vdir / "model.pt", weights_only=True)
        storage = as_trained(training) if req.precision == "auto" else req.precision
        if storage == "float16":
            state = {k: v.half() if v.is_floating_point() else v for k, v in state.items()}
        torch.save(state, folder / "model.pt")
        n_params = sum(v.numel() for v in state.values())
        shutil.copyfile(_first_tokenizer(vdir / versions.TOKENIZER_DIR), folder / "tokenizer.json")

        history = training.get("history") or {}
        info: dict[str, Any] = {
            "format": "heimgeist-1",
            "name": req.name,
            "created": datetime.now(UTC).isoformat(timespec="seconds"),
            "parameters": n_params,
            "precision": storage,
            "decoding": {**decoding(req), "strategy": req.strategy},
            "conversation": bool(training.get("conversation")),
            "model": training["model_config"],
            "training": {
                "steps": history.get("steps_done"),
                "tokens_seen": history.get("tokens_seen"),
                "final_validation_loss": entry.get("valid_loss"),
            },
        }
        ft, base = training.get("finetune"), base_info(run_dir / "artifacts")
        if ft and base:
            info["fine_tuned_from"] = {
                "name": base.get("name"), "source": base.get("source"), "lineage": base.get("lineage", []),
                "method": ft.get("method"), "trainable_parameters": ft.get("trainable"),
                "base_loss_on_new_text": base.get("new_valid_loss"),
            }
        res = entry.get("results") or {}
        if res.get("loss") is not None:
            info["evaluation"] = {"split": res.get("split"), "loss": res["loss"],
                                  "perplexity": math.exp(min(res["loss"], 50)),
                                  "bits_per_char": res.get("bits_per_char")}
        (folder / "config.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
        write_runtime(folder)
        (folder / "README.md").write_text(readme(req.name, n_params, info), encoding="utf-8")

        sample = _smoke_test(folder)

        target = _target(req.name)
        files = [f for f in sorted(folder.rglob("*")) if f.is_file() and "__pycache__" not in f.parts]
        part = target.with_name(target.name + ".part")
        with zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED) as zf:
            for f in files:
                zf.write(f, Path(req.name) / f.relative_to(folder))
        part.replace(target)
    return {"path": str(target), "bytes": target.stat().st_size, "parameters": n_params, "precision": storage,
            "sample": sample, "conversation": bool(training.get("conversation")),
            "files": [str(f.relative_to(folder)) for f in files]}


def _smoke_test(folder: Path) -> str:
    """Run generate.py in a fresh, isolated Python (no Heimgeist on its path) and return what it wrote."""
    try:
        done = subprocess.run(
            [sys.executable, "-I", "generate.py", "", "--tokens", "30", "--seed", "0", "--no-stop", "--continue"],
            cwd=folder, capture_output=True, text=True, timeout=SMOKE_TIMEOUT, encoding="utf-8",
        )
    except subprocess.TimeoutExpired:
        raise ValueError("The package did not finish its test run in time.") from None
    if done.returncode != 0:
        tail = "\n".join(done.stderr.strip().splitlines()[-6:])
        raise ValueError(f"The package failed its test run:\n{tail}")
    return done.stdout.strip()


def reveal(path: Path) -> None:
    """Show a saved package in the file manager. Only zips in the Downloads or home folder."""
    if path.suffix != ".zip" or not path.is_file() or path.parent not in {Path.home() / "Downloads", Path.home()}:
        raise ValueError("Only a saved package can be shown.")
    show_in_file_manager(path)


def show_in_file_manager(path: Path) -> None:
    """Open the file manager (Finder on macOS) with the file selected."""
    system = platform.system()
    if system == "Darwin":
        subprocess.run(["open", "-R", str(path)], check=False)
    elif system == "Windows":
        subprocess.run(["explorer", f"/select,{path}"], check=False)
    else:
        subprocess.run(["xdg-open", str(path.parent)], check=False)
