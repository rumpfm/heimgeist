"""The long explanations of the training step, shown in the assistant column behind "?".

Generic reference text for the user: no first person and nothing about the user's own data. They describe what
core/training does: keep them in step with it. Code blocks stay narrow: the column is about 34 characters wide.
"""

STEPS = """One step: the model reads one batch of text (or several, see "Batches per step"), predicts every next
token, measures its error (the loss) and changes all weights a little to reduce it.

```
tokens read = steps · tokens per step
passes      = tokens read / training tokens
```

A pass (epoch) means the model has read the whole training text once.

## More or fewer
- More: the model learns more, until it starts memorising its training text. Then the validation loss rises
while the training loss keeps falling.
- Fewer: faster, but the model may stop before it has learned what it could.

## Rules of thumb
```
under 1 pass     still learning
1 to 4 passes    good use of text
4 to 10 passes   diminishing returns
over 30 passes   mostly memorising
```

Fine-tuning usually needs only 1 to 3 passes.

## What research found
Muennighoff et al. (2023): reading the same text up to 4 times was almost as good as new text. After that,
returns fell quickly, and at around 40 passes more repetition was worthless.

"Keep the best" (expert settings) guards against training too long."""

BATCH = """How many pieces of text the model reads per step. Each piece is as long as the context length
(step 3). The weights change once per step, by the average of what all pieces suggest.

```
tokens per step = batch · context
                · batches per step
```

## Larger
- A steadier direction for each change: the noise of single pieces averages out.
- Graphics processors work faster per token on large batches.
- Needs more memory, and each step takes longer.
- Beyond some size, doubling the batch no longer halves the steps needed: compute is wasted.

## Smaller
- More, smaller changes for the same amount of text. Often learns as well per token read.
- Noisier: the loss curve jumps more.
- Less memory.

## Rules of thumb
- 8 to 64 for small models on one computer. Increase it until memory or time per step limits it.
- When the batch size doubles, a somewhat higher learning rate often works. Marek et al. (2025) found far
less than the often-quoted √2 per doubling.

## What research found
- McCandlish et al. (2018): the gradient noise scale predicts the largest useful batch size; larger batches
waste compute. It grows during training.
- Large models are trained on batches of about 0.5 to 4 million tokens (GPT-3).
- Bergsma et al. (2025, "Power Lines"): the best batch size grows with the amount of text the run reads, not
with the model's size. Runs on one computer read little, so small batches suit them.
- Marek et al. (2025): batches down to a single piece of text train well, if Adam's β2 is adjusted (see
"Batches per step")."""

OPTIMIZER = """How the gradients, the direction in which each weight should change, become actual changes.
`g` is the gradient, `η` the learning rate and `w` a weight.

## SGD with momentum
```
m = 0.9·m + g
w = w − η·m
```
- Simple, little memory: one number per weight.
- One step size for all weights. Transformers mix parts that need very different step sizes, so SGD trains
them slowly and unreliably.

## Adam
```
m = β1·m + (1−β1)·g
v = β2·v + (1−β2)·g²
w = w − η·m / (√v + ε)
```
`m` is the average direction and `v` the average size of the gradients (`β1 = 0.9`, `β2 = 0.95`). Each
weight gets its own step size: small where gradients are large or noisy.
- Fast and reliable for transformers.
- Two extra numbers per weight.

## AdamW
Adam with weight decay applied directly to the weights:

```
w = w − η·(m / (√v + ε) + λ·w)
```

- The standard for transformers (GPT-2, GPT-3, LLaMA).
- Same memory as Adam.

## What research found
Loshchilov and Hutter (2019): in Adam, weight decay added to the gradient does not work as intended;
applied separately (AdamW), it regularised better and its best value became independent of the learning
rate.

## Recommendation
AdamW, the automatic choice."""

LEARNING_RATE = """How large the changes to the weights are: the `η` in every optimiser formula. It is the most
important training setting.

## Too high
The loss jumps around, stops falling or suddenly rises to infinity (training diverges).

## Too low
The loss falls slowly and training ends before the model has learned what it could.

## Rules of thumb
- Adam and AdamW: about `1e-3` for small models, less for wider ones. The automatic choice:

```
η = 1e-3 · √(256 / d)
```

- SGD needs much larger values, around `0.05`.
- Runs that start from a model: about a tenth of the base's peak, so the base keeps what it learned.
- Annealing: where the base's run ended, so the rate keeps falling instead of rising again.
- LoRA: about 10 times the full fine-tuning rate, here the base's peak (Schulman et al. 2025).
- If the loss jumps or diverges, halve it. If it falls steadily but slowly, try double.

## What research found
GPT-3 used smaller rates for larger models:

```
125M params   6.0e-4
1.3B params   2.0e-4
175B params   0.6e-4
```"""

SCHEDULE = """How the learning rate changes over the run. After the warm-up it falls from its peak `η` to
`η_min` (see "Decays to"). `t` runs from 0 at the end of the warm-up to 1 at the last step.

```
cosine    η_min + ½(η − η_min)(1 + cos πt)
linear    η − (η − η_min)·t
constant  η
```

## Cosine (automatic in pre-training)
- Stays high for long, then falls and flattens out at the end.
- The most common choice for pre-training (GPT-3, LLaMA).

## Linear (automatic for runs that start from a model)
- Falls evenly, and stays higher for longer than a cosine to the same end.
- To zero, it ended best in a large comparison of schedules (Bergsma et al. 2025).

## Constant
- No decay. Useful for short tests or to compare runs at a fixed rate.
- The model never settles with small steps, so the final loss is usually higher.

## Why decay
Large steps find the right region quickly; small steps at the end settle into a good point within it.

## What research found
- GPT-3 used a cosine decay to 10% of the peak.
- Hägele et al. (2024): a constant rate followed by a short decay at the end matches a cosine over the whole
run. Pre-training followed by an annealing run works the same way.
- Bergsma et al. (2025): a straight line to zero beat a cosine to 10% at every model size they tried, by more
the longer the run per parameter."""

MIN_LR = """Where the learning rate ends, as a share of its peak: 0.1 ends at a tenth of it, 0 at zero.

```
η_min = η × this value
```

## A tenth (automatic in pre-training)
- Leaves the end of the decay to an annealing run, which starts at this rate and takes it to zero.
- Used by GPT-3 and many pre-training runs.

## Zero (automatic for runs that start from a model)
- The last steps hardly change the weights, so the model settles fully into what it read last.
- Annealing: training a model on a smaller set of high-quality text while the rate falls to zero (Llama 3,
  OLMo 2). The text read in this phase shapes the finished model most.
- SFT and fine-tuning: the usual choice.
- Pre-training with no annealing run after it: Bergsma et al. (2025) found zero ends better than a tenth.

## Constant schedule
With the constant schedule the rate never falls, so this setting has no effect."""

WARMUP = """Steps at the start in which the learning rate rises in a straight line from 0 to its peak.

```
η_t = η · (t + 1) / warm-up    for t < warm-up
```

## Why
At the start the weights are random and Adam has no gradient history yet, so its per-weight step sizes are
unreliable. Full-size steps then can throw training off.

## More or less
- Longer: safer start, but the first part of the run learns slowly.
- Shorter or 0: faster start. Fine for pre-norm models and fine-tuning, risky with post-norm.

## Rules of thumb
About 1% to 5% of the steps. The automatic choice is 5%, at least 10 and at most 500 steps; for fine-tuning at
most 100.

## What research found
- Liu et al. (2020): early in training, Adam's step sizes vary too much; warm-up reduces this.
- Xiong et al. (2020): pre-norm transformers can train without warm-up; post-norm ones need it.
- GPT-3 warmed up over its first 375 million tokens."""

WEIGHT_DECAY = """Shrinks every weight matrix a little at each step, towards 0:

```
w = w − η·λ·w
```

`λ` is the weight decay. Norm scales and biases are not decayed, since pulling them to 0 has no benefit.

## Higher
- Keeps weights small, which reduces memorising. Useful on small datasets.
- Too high and the model cannot keep what it learned.

## Lower or 0
- No pull on the weights. Fine with plenty of text.

## Rules of thumb
0.1 with AdamW, the automatic choice and what GPT-3 used. Plain Adam and SGD apply none here.

## What research found
Wang & Aitchison (2025): AdamW's weights are an average of its recent updates over about `1 / (η·λ)` steps.
With `η = 1e-3` and `λ = 0.1` that is 10,000 steps, so in shorter runs weight decay barely acts. When the
text is read many times, Kim et al. (2025) found much higher values than 0.1 worked best."""

GRAD_CLIP = """If the gradient as a whole is longer than a limit `c`, it is shortened to that length before the
weights change:

```
‖g‖ = √(Σ g_i²)
g = g · c / ‖g‖     if ‖g‖ > c
```

The direction stays the same; only very large changes are capped.

## Why
A single unusual batch can produce a huge gradient and undo much of what was learned in one step. Clipping
makes such a step harmless.

## More or less
- Lower: safer, but if it caps almost every step, learning slows down.
- Higher: rarely active; less protection.

## Rules of thumb
1.0, the automatic choice and what GPT-3 used. If the loss curve shows sudden spikes, lower it."""

EVAL_EVERY = """How often training pauses to measure the loss on the validation text and let the model write a
sample. Long runs are also measured at least every 30 minutes, so the curve and the samples keep coming.

Each measurement scores 20 batches of training text and 20 of validation text, and writes 60 tokens.

## More often
- A detailed curve and more chances for "Keep the best" to catch the best moment.
- Costs time: each measurement often takes as long as 15 to 50 training steps.

## Less often
- Faster training, a coarser curve.

## Rules of thumb
About 10 to 20 measurements per run. Automatic: 10."""

ACCUMULATION = """How many batches the model reads before its weights change once. The gradients of all of
them are added up, so one step learns from all their text, but only one batch has to fit in memory.

```
tokens per step = batch · context
                · batches per step
```

Example: a batch of 4 pieces of 1,024 tokens and 32 batches per step make steps of 131,072 tokens.

## More
- Steadier steps, as with a larger batch, but each takes as long as all its batches together.
- Fewer steps for the same text, and no faster: the same work, done in a different order.

## One (automatic)
- More, smaller steps for the same text, which learn at least as much per token read.
- Adam's β2 is set from the tokens per step so that small steps stay stable (see "What research found").

## When more helps
- To copy the recipe of a published model exactly, step for step.
- Training on several GPUs at once, where steps are costly to share. Heimgeist trains on one.

## What research found
Marek et al. (2025) trained language models with batches down to a single piece of text. Small batches were
as good or better per unit of compute, and less sensitive to the learning rate, provided Adam's β2 keeps the
same memory measured in tokens:

```
β2' = β2^(tokens per step' / tokens per step)
```

Heimgeist starts from β2 = 0.95 at 524,288 tokens per step (the GPT-2 recipe), kept within 0.95 to 0.999.
Their advice: use the smallest batch that keeps the hardware busy, and no gathering of batches."""

RESUME = """Training saves a checkpoint at regular intervals and when it is stopped: the weights, the optimiser's
running averages and the position in the text.

## On
If a checkpoint exists for the same settings and the same earlier steps, starting training continues from
it: after a crash, a restart of the computer or a stop, no step is repeated.

## Off
Training starts over from the first step. The checkpoint is replaced by the first new one.

A checkpoint from other settings or other data is never used. When training finishes, its checkpoint is
deleted."""

CHECKPOINT_MINUTES = """How often training saves a checkpoint (see "Continue from the last checkpoint").

```
checkpoint ≈ 12 bytes · parameters
```

Example: a model with 100 million parameters gives a checkpoint of about 1.2 GB (more with "Keep the best",
which also keeps the best weights). Only the last checkpoint is kept.

## More often
- Less training is lost when something goes wrong.
- Saving takes a few seconds each time.

## Less often
- Slightly faster; more is lost after a crash.

## Rule of thumb
Every 15 to 60 minutes for runs of several hours. Automatic: 30."""

DEVICE = """Where the model is trained.

## CPU
- Available everywhere.
- Slow for anything but small models.

## Apple GPU (MPS)
- The graphics part of Apple chips. It shares the computer's memory.
- Usually several times faster than the CPU for transformers.

## NVIDIA GPU (CUDA)
- The fastest option for training, with its own memory.

## RunPod GPU (cloud)
- A GPU rented by the hour from RunPod, set up under Plug-ins → Configure RunPod.
- The prepared text, the starting weights and the tokenizer are copied to a RunPod network volume, or to the
machine's own disk if no volume is set up. A machine with the GPU trains on them with the same code as here, and the
results come back as versions of this run.
- The computer may sleep or Heimgeist may be closed meanwhile: the machine keeps training, and the Training
Monitor picks the run up again on the next start. Without a network volume, the results wait on the machine until
then, and are lost if it ends first.
- The data leaves this computer and is stored at RunPod.

## Recommendation
Automatic picks the fastest one found on this computer. The estimated training time in the Assistant column is
measured on the chosen hardware; for a cloud GPU it is estimated from the GPU's published speed."""

SEED = """Fixes which pieces of text are drawn for each batch and in which order. With the same seed and the
same settings, a run can be repeated.

Change it to see how much results vary by chance before trusting a small difference between two settings."""

KEEP_BEST = """At the end, the model goes back to the weights from the measurement with the lowest validation loss.

## On
- Protects against training too long: once the model starts memorising, the validation loss rises, and the
weights from before that are kept.
- Only weights from a measurement can be kept, so more frequent measurements give a finer choice.

## Off
- The model ends with the weights of the last step, even if they are worse on new text."""

KEEP_AWAKE = """While training runs, the computer is kept from going to sleep, so training is never interrupted.
The screen may still turn off.

## How
- macOS: the built-in `caffeinate` tool. Without a power cable a Mac may still sleep when its battery runs low.
- Windows: the system is told that a program needs it to stay on.
- Linux: `systemd-inhibit`.

Closing the lid of a laptop usually still puts it to sleep, unless it is connected to power and an external
display.

As soon as training ends or is stopped, the computer sleeps normally again."""

DURATION = """Measured on this computer: before the estimate is shown, a few training steps of the real model
with the real batch size run on the chosen hardware.

```
time ≈ start-up
     + steps · batches per step
             · time per batch
     + measurements · time each
```

A measurement scores 40 batches without learning and writes 60 tokens.

## Why it can differ
- Other programs using the processor or graphics chip slow training down.
- Laptops slow down when they get hot or run on battery.
- The measurement is short, so it can be off by 10% to 20%.

While a training job runs, no new measurement is taken, so the estimate may be missing."""

MEMORY = """Memory training needs, estimated.

```
weights and optimiser = 16 · N bytes
activations per block ≈ s·b·d·(34 + 5·h·s/d)
```

`N` is the number of parameters, `s` the context length, `b` the batch size, `d` the embedding size and `h`
the number of heads. The activations formula (Korthikanti et al., 2022) is in bytes for 16-bit training; in
32-bit it is about double. The scores over the vocabulary come on top.

Weights, gradients and the optimiser's two averages are kept 32-bit in every number format: 4 numbers of 4
bytes per parameter.

## If it does not fit
- Smaller batch size: activations shrink in proportion.
- Shorter context (step 3): activations shrink more than in proportion.
- 16-bit precision (Architecture step) on a graphics processor: about half the activations."""

METHOD = """Which weights keep learning when a trained model is adapted to new text.

## Full fine-tuning
All weights learn.
- The best result when there is enough new text.
- Needs the most memory, and the model can forget more of what it knew.

## Freeze the lower layers
The embeddings and the lowest blocks stay fixed; only the upper blocks learn.
- Lower blocks hold general patterns, such as spelling and common words, which carry over to the new text.
- Less memory and less forgetting.

## LoRA
The original weights stay fixed. Next to a weight matrix `W`, two small matrices learn the change:

```
W' = W + B·A
A: r × d    B: d × r
```

`r` (the rank) is small, so only `2·r·d` numbers per matrix learn instead of `d²`. At the end `B·A` is
added into `W`, so the model is a plain model again.
- Very few numbers learn: little memory and little forgetting.
- Can learn less than full fine-tuning when the new text is very different.

## Recommendation
For the small models built here, full fine-tuning is fast and gives the best result: the automatic choice.
With LoRA, adapt the feed-forward layers too and use a higher learning rate: both are set automatically."""

FREEZE_LAYERS = """How many of the lowest transformer blocks stay fixed, together with the embeddings.

- More frozen: less to learn, faster, less forgetting, but less room to adapt.
- Fewer frozen: closer to full fine-tuning.

Automatic: the lower half."""

LORA_RANK = """The rank `r` of the small matrices that learn the change (see "Method").

```
learning numbers per matrix = 2 · r · d
```

- Higher: can learn larger changes, with more learning numbers.
- Lower: fewer numbers, enough for a change of style.

Rules of thumb: 4 to 16. Automatic: 8, at most `d / 8`. The original LoRA paper (Hu et al., 2021) found
small ranks often enough."""

LORA_FEED_FORWARD = """Whether LoRA also adapts the feed-forward networks, not only the attention matrices.

- On (default): every block learns the change in both parts.
- Off: only attention, as in the original LoRA paper. Fewer numbers learn.

## What research found
Biderman et al. (2024) and Schulman et al. (2025, "LoRA Without Regret") found that LoRA on attention alone
learns clearly less, even with a higher rank. With the feed-forward networks adapted, LoRA came close to full
fine-tuning."""

REPLAY = """Share of every batch taken from the text the base model was trained on.

```
0     only the new text
0.2   one piece in five is original text
```

- Higher: the model forgets less of what it knew, but learns the new text more slowly.
- 0: fastest adaptation, most forgetting.

Rules of thumb: 0.1 to 0.3 if the model should keep its old abilities. Only possible if the base came from a
project on this computer, since packages contain no training text."""

DROPOUT_FT = """Share of values set to 0 at random while fine-tuning, so the model cannot rely on single values.

- Higher: less memorising of small new texts.
- Lower: faster adaptation.

Dropout has no parameters, so it may differ from the base model's value. Empty keeps the base's value."""


ANSWER_LOSS = """

## Questions and answers
The model learns only the answers, so both losses count only answer tokens: how well it predicts each
next token of an answer, and the <|end|> that closes it. Question tokens are read but not scored.
These numbers cannot be compared with the loss of a model trained on plain text, which counts every
token."""









REMOTE_GPU = """The GPU the cloud machine has. The list shows its memory and its price per hour, on demand, in the
datacenter of the network volume.

## Automatic
The cheapest GPU free right now whose memory holds what training needs, with some room to spare.

## Choosing
- More memory allows larger batches; it does not make a step faster by itself.
- Faster GPUs (H100, A100) cost more per hour but can finish sooner: compare the estimated cost, not only the price.
- A GPU marked "none free now" may not start; Automatic avoids those."""

REMOTE_HOURS = """The machine is ended after this many hours, even if Heimgeist cannot reach it: a forgotten machine
cannot keep costing money. RunPod itself enforces it.

Training saves a checkpoint regularly. If the time runs out first, training can continue from the last checkpoint
with a new machine. Set it somewhat above the estimated training time."""

REMOTE_DURATION = """Estimated from the GPU's published speed for 16-bit numbers, of which a transformer this size
uses about a third: training needs about six operations per parameter and token (forward and backward pass).

A rough guide only. Small models and small batches use the GPU less well and take longer. The Training Monitor shows
the real speed after the first minutes."""

REMOTE_COST = """The estimated training time multiplied by the GPU's price per hour. Starting the machine and copying
the data take a few minutes more; the network volume is billed separately, per GB and month.

The RunPod window (Plug-ins → Configure RunPod) shows what is running now, its price, and the credit left."""
