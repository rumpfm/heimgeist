"""Training a language model: batches from a token stream, learning-rate schedules, and the training loop.

The loop is plain PyTorch (forward, loss, backward, clip, optimiser step), written out so every part
can be shown and explained. It reports through callbacks and can be stopped at any point; what was
learned until then is kept. It hands out checkpoints (weights, optimiser, position in the text) at regular
intervals, and a run started from one continues where the checkpoint was taken.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np
import torch

from heimgeist.core.hardware import autocast, training_running
from heimgeist.core.model.transformer import Transformer
from heimgeist.core.telemetry import Sampler

Optimizer = Literal["adamw", "adam", "sgd"]
Schedule = Literal["cosine", "linear", "constant"]
Device = Literal["cpu", "mps", "cuda"]
Precision = Literal["fp32", "bf16", "fp16"]


@dataclass(frozen=True)
class TrainConfig:
    """Every training decision, with nothing left on 'automatic'."""

    steps: int
    batch_size: int
    seq_len: int
    optimizer: Optimizer = "adamw"
    learning_rate: float = 1e-3
    min_lr_ratio: float = 0.1  # the schedule ends at this share of the peak learning rate
    warmup_steps: int = 100
    schedule: Schedule = "cosine"
    weight_decay: float = 0.1
    beta2: float = 0.95  # Adam's memory of squared gradients; higher for small steps (see steps.training.adam_beta2)
    grad_clip: float = 1.0
    eval_every: int = 100
    eval_batches: int = 20
    device: Device = "cpu"
    seed: int = 0
    keep_best: bool = False  # end with the weights that had the lowest validation loss
    replay_fraction: float = 0.0  # fine-tuning: share of each batch drawn from the base's original text
    precision: Precision = "fp32"  # bf16/fp16: mixed precision, weights and optimiser stay 32-bit
    accumulation: int = 1  # batches whose gradients add up before the weights change once
    eval_minutes: float = 0.0  # also measure when this much time passed since the last measurement (0: never)
    checkpoint_minutes: float = 0.0  # hand out a checkpoint this often (0: never)

    @property
    def tokens_per_step(self) -> int:
        return self.batch_size * self.accumulation * self.seq_len

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def available_devices() -> list[Device]:
    out: list[Device] = ["cpu"]
    if torch.backends.mps.is_available():
        out.insert(0, "mps")
    if torch.cuda.is_available():
        out.insert(0, "cuda")
    return out


# ==== learning rate =================================================================================


def lr_at(step: int, cfg: TrainConfig) -> float:
    """Learning rate for a step (0-based): linear warm-up from 0, then the schedule down to min_lr_ratio."""
    peak, low = cfg.learning_rate, cfg.learning_rate * cfg.min_lr_ratio
    if cfg.warmup_steps and step < cfg.warmup_steps:
        return peak * (step + 1) / cfg.warmup_steps
    if cfg.schedule == "constant":
        return peak
    progress = (step - cfg.warmup_steps) / max(1, cfg.steps - cfg.warmup_steps)
    progress = min(1.0, max(0.0, progress))
    if cfg.schedule == "linear":
        return peak - (peak - low) * progress
    return low + 0.5 * (peak - low) * (1 + math.cos(math.pi * progress))


# ==== data ==========================================================================================


IGNORE = -100  # a target the loss skips (PyTorch's cross-entropy leaves it out)


class TokenStream:
    """All texts of a split as one long sequence of token ids; training windows are cut out of it.

    With a ``mask`` (1 per token that is learned, 0 per token that is only read, see core/conversation.py) the
    targets of the tokens that are only read are set to IGNORE, so the loss leaves them out.

    With ``lengths`` (tokens per record, each record followed by one end-of-text token, as in a token file) the
    windows are aligned to the records: each starts where a record starts and holds as many whole records as fit.
    Conversations need this: a window cut in the middle of one would teach answers whose question was cut off.
    A record that does not fit whole is not learned in that window (the next window starts with it), unless it
    is the first: a record longer than a window is learned as far as it goes.
    """

    def __init__(self, ids: np.ndarray, mask: np.ndarray | None = None, lengths: np.ndarray | None = None):
        self.ids = ids
        self.mask = mask
        self._queue = np.empty(0, dtype=np.int64)  # window starts left in the current pass
        self.starts: np.ndarray | None = None  # where each record starts (aligned windows)
        self.ends: np.ndarray | None = None  # where each record's end-of-text token is
        self._packed: dict[int, np.ndarray] = {}
        if lengths is not None and len(lengths):
            ends = np.cumsum(np.asarray(lengths, dtype=np.int64) + 1) - 1
            self.starts, self.ends = np.concatenate([[0], ends[:-1] + 1]), ends

    def __len__(self) -> int:
        return len(self.ids)

    @property
    def aligned(self) -> bool:
        return self.starts is not None

    def packed(self, seq_len: int) -> np.ndarray:
        """Window starts that together hold every record once: each window starts at a record and takes the
        records after it as long as they fit whole."""
        if seq_len not in self._packed:
            assert self.starts is not None and self.ends is not None
            last = len(self.ids) - seq_len - 1
            out: list[int] = []
            i, n = 0, len(self.starts)
            while i < n:
                s = int(self.starts[i])
                out.append(min(s, last))  # the last windows end with the text (see ``windows``)
                j = int(np.searchsorted(self.ends, s + seq_len, side="right")) - 1
                i = max(j + 1, i + 1)
            self._packed[seq_len] = np.unique(np.array(out, dtype=np.int64))
        return self._packed[seq_len]

    def batch(self, batch_size: int, seq_len: int, gen: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        """Random windows, e.g. for measuring the loss on a sample."""
        if self.aligned:
            return self.windows(gen.choice(self.packed(seq_len), size=batch_size), seq_len)
        return self.windows(gen.integers(0, len(self.ids) - seq_len - 1, size=batch_size), seq_len)

    def train_batch(self, batch_size: int, seq_len: int, gen: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        """The next windows of the current pass through the text. A pass is cut into windows that together hold
        every token, shuffled; each pass cuts at a new offset. Unlike random draws, nothing is left out."""
        return self.windows(self.next_starts(batch_size, seq_len, gen), seq_len)

    def next_starts(self, batch_size: int, seq_len: int, gen: np.random.Generator) -> np.ndarray:
        """Where the next training windows begin (also used to show the windows training reads)."""
        while len(self._queue) < batch_size:
            if self.aligned:
                self._queue = np.concatenate([self._queue, gen.permutation(self.packed(seq_len))])
                continue
            last = len(self.ids) - seq_len - 1
            offset = int(gen.integers(0, seq_len))
            starts = np.unique(np.clip(np.arange(offset - seq_len, last + seq_len, seq_len), 0, last))
            self._queue = np.concatenate([self._queue, gen.permutation(starts)])
        starts, self._queue = self._queue[:batch_size], self._queue[batch_size:]
        return starts

    def windows(self, starts: np.ndarray, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The windows at ``starts``; the targets are the same windows shifted by one token."""
        x = np.stack([self.ids[s : s + seq_len] for s in starts]).astype(np.int64)
        y = np.stack([self.ids[s + 1 : s + seq_len + 1] for s in starts]).astype(np.int64)
        if self.mask is not None:
            learned = np.stack([self.mask[s + 1 : s + seq_len + 1] for s in starts])
            y[learned == 0] = IGNORE
        if self.starts is not None and self.ends is not None:
            pos = np.arange(1, seq_len + 1)  # target t is the token at s + 1 + t
            for row, s in enumerate(np.asarray(starts).tolist()):
                first = int(np.searchsorted(self.starts, s))  # the first record that starts in the window
                if first >= len(self.starts):
                    y[row, :] = IGNORE
                    continue
                y[row, s + pos <= self.starts[first]] = IGNORE  # the end of a record cut off at the start
                last = int(np.searchsorted(self.ends, s + seq_len, side="right")) - 1  # the last whole record
                if last >= first:
                    y[row, s + pos > self.ends[last]] = IGNORE  # a record cut off at the end: in the next window
        return torch.from_numpy(x), torch.from_numpy(y)


def mixed_batch(main: TokenStream, extra: TokenStream | None, fraction: float, batch_size: int, seq_len: int,
                gen: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """A batch from ``main`` in which each row comes from ``extra`` with probability ``fraction``."""
    if extra is None or fraction <= 0:
        return main.train_batch(batch_size, seq_len, gen)
    k = int(gen.binomial(batch_size, fraction))
    parts = [s.train_batch(n, seq_len, gen) for s, n in ((main, batch_size - k), (extra, k)) if n]
    return torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])


def make_stream(texts: list[str], encode: Callable[[str], list[int]], eos: int) -> TokenStream:
    ids: list[int] = []
    for t in texts:
        ids.extend(encode(t))
        ids.append(eos)  # marks where one text ends, so the model learns to end texts too
    return TokenStream(np.array(ids, dtype=np.int32))


# ==== optimiser =====================================================================================


def make_optimizer(model: torch.nn.Module, cfg: TrainConfig) -> torch.optim.Optimizer:
    """Weight decay only on matrices: decaying norm scales and biases pulls them towards 0 for no benefit."""
    trainable = [p for p in model.parameters() if p.requires_grad]  # frozen weights (fine-tuning) stay out
    decay = [p for p in trainable if p.dim() >= 2]
    no_decay = [p for p in trainable if p.dim() < 2]
    groups = [{"params": decay, "weight_decay": cfg.weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    if cfg.optimizer == "sgd":
        return torch.optim.SGD(groups, lr=cfg.learning_rate, momentum=0.9)
    if cfg.optimizer == "adam":
        for g in groups:
            g["weight_decay"] = 0.0  # plain Adam: no decoupled weight decay
        return torch.optim.Adam(groups, lr=cfg.learning_rate, betas=(0.9, cfg.beta2))
    return torch.optim.AdamW(groups, lr=cfg.learning_rate, betas=(0.9, cfg.beta2))


# ==== the loop ======================================================================================


@dataclass
class History:
    """What happened during training, for charts and reports."""

    points: list[dict[str, float]] = field(default_factory=list)  # step, train loss (averaged), lr, grad norm
    evals: list[dict[str, float]] = field(default_factory=list)  # step, train loss, valid loss
    samples: list[dict[str, Any]] = field(default_factory=list)  # step, text (whatever ``sample`` returns)
    steps_done: int = 0
    tokens_seen: int = 0
    seconds: float = 0.0
    stopped_early: bool = False
    diverged: bool = False
    best_step: int | None = None  # measurement with the lowest validation loss
    restored_best: bool = False  # the weights of best_step were restored at the end
    seconds_per_step: float = 0.0  # in this session, measurements included: for the time left
    resumed_from: int | None = None  # the step of the checkpoint this run continued from
    checkpoint_step: int | None = None  # the step of the last checkpoint handed out
    checkpoint_time: float | None = None  # when it was taken (seconds since the epoch)
    run_id: str = ""  # names the run; kept when a run continues from a checkpoint
    snapshots: list[int] = field(default_factory=list)  # steps at which an epoch ended and a snapshot was handed out
    # How the computer worked, at every report: seconds, step, tokens per second since the last reading, and the
    # readings of core/telemetry (memory of the process and on the device, GPU use and memory, CPU use).
    perf: list[dict[str, Any]] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@torch.no_grad()
def estimate_loss(model: Transformer, stream: TokenStream, cfg: TrainConfig, device: torch.device) -> float:
    """Mean loss over fixed batches (the same ones at every evaluation, so the numbers are comparable)."""
    model.eval()
    gen = np.random.default_rng(12345)
    losses = []
    for _ in range(cfg.eval_batches):
        x, y = stream.batch(cfg.batch_size, cfg.seq_len, gen)
        with autocast(device.type, cfg.precision):
            _, loss = model(x.to(device), y.to(device))
        assert loss is not None
        losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


def train(
    model: Transformer,
    train_stream: TokenStream,
    valid_stream: TokenStream,
    cfg: TrainConfig,
    *,
    on_progress: Callable[[History, str], None],
    sample: Callable[[Transformer], Any],
    should_stop: Callable[[], bool],
    replay_stream: TokenStream | None = None,
    checkpoint: Callable[[dict[str, Any]], None] | None = None,
    resume: dict[str, Any] | None = None,
    snapshot: Callable[[Transformer, History], None] | None = None,
    snapshot_every: int = 0,
    snapshot_seconds: float = 0.0,
    run_id: str = "",
) -> History:
    """Train in place. ``on_progress`` is called regularly with the history so far; ``should_stop`` ends
    training early (the model keeps what it learned).

    ``checkpoint`` receives the full training state every ``cfg.checkpoint_minutes`` and when training is
    stopped early; passing such a state back as ``resume`` continues from it.

    ``snapshot`` is called with the model and the history every ``snapshot_every`` steps (e.g. at the end of
    each epoch), except at the last step (the finished model is the run's own result), and only once
    ``snapshot_seconds`` of training have passed since the start or the last snapshot: a model that is quick to
    train again is not worth a copy. The model is measured first, so the history ends with its loss then.
    """
    with training_running(), Sampler(torch.device(cfg.device).type) as sampler:
        return _train(model, train_stream, valid_stream, cfg, on_progress, sample, should_stop, replay_stream,
                      checkpoint, resume, snapshot, snapshot_every, snapshot_seconds, run_id, sampler)


REPORT_SECONDS = 2.0  # the live view is updated at least this often
PERF_KEEP = 2000  # readings kept in the history; beyond, every other old one is dropped


def _thin(perf: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every other reading of the older half, so a long run's history stays small but covers all of it."""
    half = len(perf) // 2
    return perf[:half:2] + perf[half:]


def _to_cpu(x: Any) -> Any:
    if isinstance(x, torch.Tensor):
        return x.detach().to("cpu", copy=True)
    if isinstance(x, dict):
        return {k: _to_cpu(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return type(x)(_to_cpu(v) for v in x)
    return x


def _train(
    model: Transformer,
    train_stream: TokenStream,
    valid_stream: TokenStream,
    cfg: TrainConfig,
    on_progress: Callable[[History, str], None],
    sample: Callable[[Transformer], Any],
    should_stop: Callable[[], bool],
    replay_stream: TokenStream | None,
    checkpoint: Callable[[dict[str, Any]], None] | None,
    resume: dict[str, Any] | None,
    snapshot: Callable[[Transformer, History], None] | None = None,
    snapshot_every: int = 0,
    snapshot_seconds: float = 0.0,
    run_id: str = "",
    sampler: Sampler | None = None,
) -> History:
    device = torch.device(cfg.device)
    model.to(device).train()
    opt = make_optimizer(model, cfg)
    # float16 has a narrow range: small gradients would round to 0, so the loss is scaled up first.
    scaler = torch.amp.GradScaler(device.type) if cfg.precision == "fp16" else None
    gen = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)
    h = History(run_id=run_id)
    log_every = max(1, cfg.steps // 300)
    window: list[float] = []
    norms: list[float] = []
    best: dict[str, Any] = {"valid": math.inf, "state": None}
    if resume is not None:
        model.load_state_dict(resume["model"])
        opt.load_state_dict(resume["optimizer"])
        if scaler is not None and resume.get("scaler"):
            scaler.load_state_dict(resume["scaler"])
        gen.bit_generator.state = resume["gen"]
        torch.set_rng_state(resume["torch_rng"])
        train_stream._queue = resume["queue"].numpy()
        if replay_stream is not None and resume.get("replay_queue") is not None:
            replay_stream._queue = resume["replay_queue"].numpy()
        h = History(**resume["history"])
        h.resumed_from, h.stopped_early, h.restored_best = h.steps_done, False, False
        best = {"valid": resume["best_valid"], "state": resume.get("best_state")}
        resume.clear()  # weights and optimiser were copied in: let the loaded tensors go
    start_step, previous_seconds = h.steps_done, h.seconds
    started = last_report = last_eval = last_checkpoint = last_snapshot = time.monotonic()

    def elapsed() -> float:
        return previous_seconds + time.monotonic() - started

    def state() -> dict[str, Any]:
        h.seconds = elapsed()
        return {
            "model": _to_cpu(model.state_dict()),
            "optimizer": _to_cpu(opt.state_dict()),
            "scaler": scaler.state_dict() if scaler is not None else None,
            "gen": gen.bit_generator.state,
            "torch_rng": torch.get_rng_state(),
            "queue": torch.from_numpy(train_stream._queue.copy()),
            "replay_queue": torch.from_numpy(replay_stream._queue.copy()) if replay_stream is not None else None,
            "history": h.to_json(),
            "best_valid": best["valid"],
            "best_state": best["state"],
        }

    def save_checkpoint() -> None:
        nonlocal last_checkpoint
        if checkpoint is None:
            return
        h.checkpoint_step, h.checkpoint_time = h.steps_done, time.time()
        checkpoint(state())
        last_checkpoint = time.monotonic()

    def evaluate(step: int) -> None:
        nonlocal last_eval
        last_eval = time.monotonic()
        train_loss = estimate_loss(model, train_stream, cfg, device)
        valid_loss = estimate_loss(model, valid_stream, cfg, device)
        h.evals.append({"step": step, "train": train_loss, "valid": valid_loss})
        h.samples.append({"step": step, "text": sample(model)})
        if valid_loss < best["valid"]:
            best["valid"] = valid_loss
            h.best_step = step
            if cfg.keep_best:
                best["state"] = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}

    perf_last = {"t": time.monotonic(), "tokens": h.tokens_seen}

    def read_perf() -> None:
        """A reading of how the computer works, with the tokens per second since the last one."""
        now = time.monotonic()
        dt = now - perf_last["t"]
        if dt < 0.5 and h.perf:
            return
        tps = (h.tokens_seen - perf_last["tokens"]) / dt if dt > 0 else None
        perf_last.update(t=now, tokens=h.tokens_seen)
        h.perf.append({"t": round(elapsed(), 2), "step": h.steps_done,
                       "tokens_per_s": round(tps, 1) if tps is not None else None,
                       **(sampler.latest() if sampler is not None else {})})
        if len(h.perf) > PERF_KEEP:
            h.perf = _thin(h.perf)

    def next_batch() -> tuple[torch.Tensor, torch.Tensor]:
        return mixed_batch(train_stream, replay_stream, cfg.replay_fraction, cfg.batch_size, cfg.seq_len, gen)

    if resume is None:
        evaluate(0)
        on_progress(h, "Measuring the untrained model…")
    else:
        on_progress(h, f"Continuing from step {h.steps_done:,}…")
    for step in range(start_step, cfg.steps):
        if should_stop():
            h.stopped_early = True
            break
        lr = lr_at(step, cfg)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        total = torch.zeros((), device=device)
        for _ in range(cfg.accumulation):  # gradients of several batches add up before one change
            x, y = next_batch()
            with autocast(device.type, cfg.precision):
                _, loss = model(x.to(device), y.to(device))  # 1. predict every next token
            assert loss is not None
            part = loss / cfg.accumulation  # the change follows the average over all batches
            (scaler.scale(part) if scaler is not None else part).backward()  # 2. how should each weight change?
            total += loss.detach()
        mean_loss = float(total) / cfg.accumulation
        if not math.isfinite(mean_loss):
            h.diverged = True
            break
        if scaler is not None:
            scaler.unscale_(opt)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(opt)  # skipped if the scaled gradients overflowed
            scaler.update()
        else:
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)  # 3. cap the step size
            opt.step()  # 4. change the weights
        window.append(mean_loss)
        norms.append(float(norm))
        h.steps_done = step + 1
        h.tokens_seen += cfg.tokens_per_step
        now = time.monotonic()
        h.seconds = elapsed()
        h.seconds_per_step = (now - started) / (h.steps_done - start_step)
        report = now - last_report >= REPORT_SECONDS
        if h.steps_done % log_every == 0 or h.steps_done == cfg.steps:
            h.points.append({"step": h.steps_done, "train": float(np.mean(window)), "lr": lr,
                             "grad_norm": float(np.mean(norms))})
            window, norms = [], []
            report = True
        epoch_end = bool(snapshot and snapshot_every and h.steps_done % snapshot_every == 0
                         and h.steps_done < cfg.steps and now - last_snapshot >= snapshot_seconds)
        if (h.steps_done % cfg.eval_every == 0 or h.steps_done == cfg.steps or epoch_end
                or (cfg.eval_minutes and now - last_eval >= cfg.eval_minutes * 60)):
            evaluate(h.steps_done)
            report = True
        if epoch_end:
            assert snapshot is not None
            h.snapshots.append(h.steps_done)
            snapshot(model, h)
            model.train()
            last_snapshot = time.monotonic()
            report = True
        if cfg.checkpoint_minutes and now - last_checkpoint >= cfg.checkpoint_minutes * 60 \
                and h.steps_done < cfg.steps:
            save_checkpoint()
            report = True
        if report:
            last_report = time.monotonic()
            h.seconds = elapsed()
            read_perf()
            on_progress(h, f"Step {h.steps_done:,} of {cfg.steps:,} · loss {h.points[-1]['train']:.3f}"
                        if h.points else f"Step {h.steps_done:,} of {cfg.steps:,}")
    if h.stopped_early and h.steps_done and h.evals and h.evals[-1]["step"] != h.steps_done:
        evaluate(h.steps_done)  # measure where training stopped
    if h.stopped_early and h.steps_done > start_step:
        save_checkpoint()  # a later run can continue from here
    if cfg.keep_best and best["state"] is not None and h.evals and h.best_step != h.evals[-1]["step"]:
        model.load_state_dict(best["state"])
        h.restored_best = True
    h.seconds = elapsed()
    model.eval()
    return h
