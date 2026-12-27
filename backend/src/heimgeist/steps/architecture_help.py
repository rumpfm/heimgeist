"""The long explanations of the architecture step, shown in the assistant column behind "?".

Generic reference text for the user: no first person and nothing about the user's own data. They describe what
core/model does: keep them in step with it. Code blocks stay narrow: the column is about 34 characters wide.
"""

LAYERS = """A layer (or block) is one round of thinking. Each block does two things to every token:

```
x = x + Attention(Norm(x))
x = x + FeedForward(Norm(x))
```

- Attention: each token gathers information from the tokens before it.
- Feed-forward: each token works on what it gathered, on its own.

The `x +` keeps the input (a residual connection), so every block only adds a correction. Blocks are stacked:
lower ones tend to learn spelling and word forms, higher ones grammar and meaning.

## What it costs
With `d` = embedding size (step 3), each block has about

```
12 · d²  parameters
```

(4·d² in attention, 8·d² in the feed-forward network). Time per token grows in proportion to the number of
layers.

## More or fewer
- More: patterns that need several steps, such as agreement over a long sentence or following an instruction.
But a slower model, and deep models are harder to train.
- Fewer: faster and enough for local patterns (spelling, common phrases). One layer struggles with anything
that needs combining information.

## Rules of thumb
- 4 to 8 layers for small experiments, 12 for a model the size of GPT-2 small.
- `d / layers` between about 30 and 130. Examples:

```
GPT-2 small    768 / 12  = 64
GPT-3 2.7B    2560 / 32  = 80
LLaMA 7B      4096 / 32  = 128
```

- Spend a larger model budget on both: wider and deeper together.

## What research found
- Kaplan et al. (2020): at the same number of parameters, `d / layers` could vary by a factor of 40 and the
loss changed only slightly. The total size matters far more than the shape.
- Levine et al. (2020): the best depth grows with model size. GPT-3 models up to 10 billion parameters were
probably too shallow for their size.
- Eldan and Li (2023): tiny models with one layer struggled to follow instructions; depth mattered more for
that than width."""

HEADS = """Attention lets each token look back and pick what matters to it. A head does this once:

```
q, k, v = x·Wq, x·Wk, x·Wv
score(i,j) = q_i · k_j / √d_h
weights = softmax(scores)
out_i = Σ_j weights(i,j) · v_j
```

`q` (query) asks, `k` (key) answers how well it matches, `v` (value) is what is passed on. Only earlier tokens
are visible.

## Several heads
The `d` numbers of a token are split into `h` heads of `d_h = d / h` numbers. Each head attends on its own, so
one can follow the previous word while another finds the subject of the sentence. Their results are joined
again.

The number of heads does not change the number of parameters: the attention matrices are always `d × d`.

## More or fewer
- More heads: more different things to look at in parallel, but each sees fewer numbers.
- Fewer heads: each head sees more, but there are fewer of them.
- Below about 16 numbers per head, a head can hardly tell tokens apart.

## Rules of thumb
- 64 numbers per head: `h = d / 64`. GPT-2 and GPT-3 small use 64, LLaMA uses 128.
- `d` must be divisible by `h`. With rotary positions, `d_h` must also be even.

## What research found
- Vaswani et al. (2017): a single head was clearly worse than 8; very many tiny heads were worse too.
- Michel et al. (2019): after training, many heads could be removed with little loss. Heads are redundant, so
their exact number matters less than the total width."""

ACTIVATION = """The non-linear function inside the feed-forward network. Without it, stacked layers would
collapse into one linear map and could not learn curved relationships.

```
ReLU(x)   = max(0, x)
GELU(x)   = x · Φ(x)
SwiGLU(x) = (Swish(x·W1) ⊙ x·W3)·W2
Swish(z)  = z · sigmoid(z)
```

`Φ` is the normal distribution's cumulative function, `⊙` multiplies element by element.

## ReLU
Used by the original Transformer.
- Simple and fast.
- Values below 0 give a gradient of exactly 0, so some units can stop learning.

## GELU
Used by GPT-2 and BERT.
- A smooth ReLU: small negative values still pass a little gradient.
- Slightly better than ReLU in most comparisons.

## SwiGLU
Used by LLaMA, PaLM and Mistral.
- One matrix computes values, a second one a gate that decides how much of each passes.
- Three matrices instead of two, so `d_ff` is set to `8/3 · d` to keep the same size.
- Usually the best quality at the same size.

## What research found
Shazeer (2020): with parameters and compute held equal, gated variants such as SwiGLU and GEGLU trained to a
lower loss than ReLU and GELU.

## Recommendation
SwiGLU, the automatic choice."""

D_FF = """The width of the feed-forward network inside every block: each token's `d` numbers are expanded to
`d_ff` numbers and brought back.

```
FFN(x) = act(x·W1)·W2
W1: d × d_ff    W2: d_ff × d
```

This network holds about two thirds of a block's parameters. It is often described as the model's memory for
facts and phrases.

## Usual sizes
```
ReLU, GELU    d_ff = 4 · d
SwiGLU        d_ff = 8/3 · d
```

Both give about `8 · d²` parameters per block. Empty uses this rule.

## More or less
- Larger: more capacity to store patterns, more parameters and time.
- Smaller: a lighter model. Below about `2 · d` quality usually drops.

## What research found
Kaplan et al. (2020): `d_ff / d` could vary widely with only small changes in loss, as long as the total size
stayed the same."""

NORM = """Normalisation keeps the numbers flowing through the model in a steady range, so that no layer
receives values that are far too large or too small.

```
LayerNorm(x) = g ⊙ (x − μ) / σ + b
RMSNorm(x)   = g ⊙ x / RMS(x)
RMS(x) = √(mean(x²))
```

`μ` and `σ` are the mean and standard deviation of a token's numbers, `g` and `b` are learned.

## LayerNorm
Used by the original Transformer, GPT-2 and BERT.
- Centres and scales.
- `2 · d` parameters per norm.

## RMSNorm
Used by LLaMA and Mistral.
- Only scales: one statistic less to compute, `d` parameters.

## What research found
Zhang and Sennrich (2019): RMSNorm reached comparable quality to LayerNorm and reduced the running time by
7% to 64% on different models.

## Recommendation
RMSNorm, the automatic choice. The difference in quality is small."""

NORM_POSITION = """Where normalisation sits in each block.

```
Post-norm  x = Norm(x + F(x))
Pre-norm   x = x + F(Norm(x))
```

`F` is attention or the feed-forward network.

## Post-norm
The original Transformer.
- The main path is normalised after every block, so gradients have to pass all norms on the way back.
- Needs a learning-rate warm-up, and deep models often fail to train.

## Pre-norm
GPT-2 and nearly every model since.
- The main path `x` runs through all blocks untouched, which keeps gradients healthy.
- Adds one final norm before the output layer.
- Trains reliably at any depth.

## What research found
Xiong et al. (2020): pre-norm Transformers trained well without a warm-up stage, where post-norm needed one.

## Recommendation
Pre-norm, the automatic choice."""

BIAS = """Whether the linear layers add a learned vector after the matrix product:

```
on    y = x·W + b
off   y = x·W
```

## On
GPT-2 and BERT.
- A few more parameters: `b` has one number per output.
- Can shift values without changing the matrix.

## Off
LLaMA, PaLM and most recent models.
- Slightly fewer parameters and simpler.
- The norms already learn a scale, so little is lost.

## What research found
Chowdhery et al. (2022), PaLM: no biases increased training stability for large models.

## Recommendation
Off, the automatic choice. For small models the difference is negligible."""

DROPOUT = """During training, a share `p` of the values is set to 0 at random, and the rest is scaled up so that
the sum stays the same on average:

```
y = x ⊙ mask / (1 − p)
mask_i = 0 with probability p
```

When the model writes or is evaluated, nothing is dropped.

## What it does
The model cannot rely on any single value, so it learns patterns that hold up, instead of memorising its
training text.

## More or less
- Higher (0.1 to 0.3): less memorising on small datasets. Learning is slower and the training loss stays
higher.
- 0: fastest learning. Right when there is far more text than parameters.

## Rules of thumb
```
tokens per parameter   dropout
under 1                0.2
1 to 20                0.1
over 20                0
```

The automatic choice follows this table. Watch the gap between training and validation loss in step 5: a
growing gap calls for more dropout.

## What research found
- Srivastava et al. (2014) introduced dropout to reduce overfitting.
- The original Transformer used 0.1. Large language models trained on far more text than they could memorise
often use 0.
- Liu et al. (2025): when every text is read once, models trained without dropout were better in loss and in
later fine-tuning; even dropout only at the start hurt.
- Xue et al. (2023): when text is read many times, dropout was the most effective guard against the model
getting worse from repetition."""

SEED = """A number that fixes the random starting weights. The same seed with the same settings gives exactly
the same model before training.

- Change it to see how much results vary by chance. If two seeds differ more than two settings, the
difference between the settings is not meaningful.
- It does not affect which text is drawn in training: that has its own seed in step 5."""

PRECISION = """How many bits each number has while the model trains. Fewer bits are faster and take less
memory, but are less exact. The trained weights are always saved in 32-bit; an export can store them in
16-bit.

```
format     bits  exponent  digits
float32     32       8       ~7
bfloat16    16       8       ~3
float16     16       5       ~3
```

The exponent sets the range: float16 reaches at most 65,504 and rounds very small numbers to 0. bfloat16 has
the same range as float32 but fewer digits.

## 32-bit
- Exact and simple. Works on every processor.
- The safe choice on a CPU: many processors compute 16-bit numbers far slower.

## 16-bit (mixed precision)
Matrix products run in 16 bits. Weights, their updates and the optimiser stay 32-bit, so small changes are not
lost.
- Faster on graphics processors, and the activations need about half the memory.
- bfloat16: no special measures needed. Supported by recent NVIDIA GPUs and Apple chips.
- float16: the loss is multiplied by a large factor before the gradients are computed, so that small gradients
do not round to 0 (loss scaling).

## 8-bit and less
Used to run finished models with less memory (quantisation) and for optimiser states in large training runs.
Training the weights themselves in 8 bits needs special hardware and methods, so it is not offered here.

## What research found
Micikevicius et al. (2018): training with 16-bit arithmetic, a 32-bit copy of the weights and loss scaling
matched 32-bit training; 16-bit math ran 2 to 8 times faster on GPUs of that time.

## Recommendation
Automatic: 16-bit on a graphics processor where it works, 32-bit on a CPU. The format does not change the
model; it can be trained in one format and exported in another."""

PARAMS = """Learnable parameters are the numbers that training adjusts. Everything the model knows is stored in
them.

## Where they are
```
token table   V · d
each block    ≈ 12 · d²
output        V · d   (0 if tied)
```

`V` is the vocabulary size and `d` the embedding size. Normalisation adds a few `d`-sized vectors, learned
positions `n · d`.

Fixed tables, such as sinusoidal or rotary positions, are computed and not learned, so they do not count.

## Why it matters
- Memory: training keeps 16 bytes per parameter (32-bit weights, gradients and the optimiser's two averages).
- Data: a model with many parameters and little text memorises it. Compare with the training tokens."""

WEIGHTS = """Every weight matrix and vector of the model, with its shape. Multiplying the numbers of a shape gives
its count; the counts add up to the parameters of the model.

## Reading a shape
Shapes are written as PyTorch stores them: (outputs × inputs). A layer computes `y = x · Wᵀ`, so a weight of
shape (1,408 × 512) turns 512 numbers per token into 1,408.

```
(1,408 × 512) = 720,896 numbers
× 8 blocks    = 5,767,168
```

## Where the sizes come from
- Vocabulary: the trained tokenizer (Tokenizer step).
- d_model and the context length: the Embeddings step.
- Layers, heads and d_ff: this step.

## Not listed
- Fixed tables (sinusoidal or rotary positions): computed, not learned.
- The attention heads: they share the Q, K and V matrices. Each head reads its own slice of their outputs,
so more heads do not add weights.
- With weight tying, the output layer: it reuses the token embeddings."""

SHAPES = """The shape of the numbers at each stage, for one batch passing through the model once.

## The letters
- `B`: windows per batch (Training step).
- `T`: tokens per window, up to the context length.

## Example
With 8 heads and d_model 512, each head gets 512 / 8 = 64 numbers per token:

```
Q          (B, T, 512)
→ heads    (B, 8, T, 64)
→ scores   (B, 8, T, T)
```

The scores compare every token with every earlier one: `T × T` per head. That is why memory and time grow
with the square of the context length, although it adds no weights.

## What stays the same
Every block takes `(B, T, d_model)` and gives back the same shape, so blocks can be stacked. Only the
feed-forward layer widens the numbers to `d_ff` inside the block, and the last step widens them to one score
per vocabulary token."""

SIZE_FIT = """Whether the model's size suits the amount of training text.

## The rule of thumb
`N` = parameters, `D` = training tokens.

```
D / N  under 5     too large
D / N  5 to 20     a good fit
D / N  over 20     could be larger
```

## Where it comes from
- Hoffmann et al. (2022): for the best model at a given compute budget, parameters and tokens should grow
together, at about 20 tokens per parameter. One pass over the text, `D / N = 20`, is the lower end of the
range.
- Muennighoff et al. (2023): with limited text, training on it up to 4 times was almost as good as new text.
After that, returns fell fast, and at around 40 passes repeating was worthless. Four passes at 20 tokens per
parameter give `D / N = 5`, the upper end.

Both studies trained models with hundreds of millions to billions of parameters. For small models the numbers
are a guide, not a law.

## What to do
- Too large: fewer layers (here), or a smaller embedding size in step 3. More text is better still.
- Could be larger: more layers or a larger embedding size, if the training time allows.
- Check the result in step 5: a validation loss that rises while the training loss falls means the model
memorises."""

MODEL_TYPE = """Transformers come in three types. Heimgeist builds decoder-only models, because its task is to
continue text.

## Decoder-only
Reads the text from left to right and predicts the next token. Each token sees only the tokens before it.

```
p(x1 … xn) = Π p(x_t | x1 … x_(t−1))
```

- Can write text of any length, one token at a time.
- Questions and answers work too: the answer is simply the text that continues the question. Chat models are
trained this way.
- Examples: GPT, LLaMA, Mistral.

## Encoder-only
Sees the whole text at once, in both directions. It is trained by hiding some words and predicting them:

```
The [MASK] sat on the mat  →  cat
```

- Very good at understanding a text: classifying it, finding similar texts, marking names.
- Cannot write new text freely, so it does not fit a task that continues text.
- Examples: BERT, RoBERTa.

## Encoder-decoder
An encoder reads an input in full; a decoder writes an output and looks at the encoder's result through extra
attention layers (cross-attention).

```
input
  ↓
Encoder
  ↓  (cross-attention)
Decoder
  ↓
output
```

- Suited to tasks with a clear input and output: translation, summaries.
- Needs data in pairs, and is trained only on producing the output.
- Examples: the original Transformer, T5, BART.

## Why only one type here
Each type needs its own kind of data, training objective, evaluation and way of being used. A different type
would be a different task, not a different setting. In practice, decoder-only models trained on enough text
handle most text tasks well, which is why most current language models are of this type."""

SUMMARY = """The model as it was built, before any training.

Learnable parameters: the numbers training adjusts; everything the model will know is stored in them. The line
under the count shows where they are.

Blocks: the model is a stack of identical blocks. Each lets every token look at the tokens before it (attention)
and then work on what it gathered (feed-forward). More blocks let the model combine more steps of reasoning.

Numbers per token: every token is carried through the model as this many numbers. Attention heads split them into
groups that each look for something different.

Context length: the most tokens the model reads at once; text before that is out of its view.

Training memory: an estimate of what training needs for the weights, their gradients and the optimizer state,
without the activations of a batch.

Loss before training: how surprised the model is by the real next token. With random weights it should be close
to guessing uniformly among all tokens, ln(vocabulary size); training pushes it far below."""
