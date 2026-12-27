"""The long explanations of the embeddings step, shown in the assistant column behind "?".

Generic reference text for the user: no first person and nothing about the user's own data. They describe what
core/model does: keep them in step with it.
"""

D_MODEL = """Every token is turned into a list of `d` numbers, its embedding. The same `d` is the width of the
whole model: every layer reads and writes vectors of this length. It decides how much the model can note down
about each token and its surroundings.

## What it costs
With `V` = vocabulary size and `L` = number of layers (step 4), the model has about

```
parameters ≈ V·d + 12·L·d²

V·d       embedding table
12·L·d²   transformer layers
```

Doubling `d` doubles the embedding table and makes the layers about 4 times larger.

## Too small or too large
- Too small: tokens cannot be told apart well and the loss stops falling early (underfitting).
- Too large: slower training, more memory, and the model can memorise a small text instead of learning from it.

## Rules of thumb
Starting points from experience, by the size of the training text in tokens:

```
under 1 million      64 – 128
1 to 10 million     128 – 256
10 to 100 million   256 – 512
above 100 million   512 – 1,024
```

- Use a multiple of the number of attention heads, with about 32 to 64 numbers per head: `d / heads`.
- An even number per head is required for RoPE.
- Compare parameters with training tokens. Far more parameters than tokens invites memorising; large models
are often trained on about 20 tokens per parameter.

## What research found
- Vaswani et al. (2017), the original Transformer: `d = 512` with 8 heads of 64.
- Kaplan et al. (2020): the loss depends mostly on the total number of parameters, data and compute. Trading
width against depth at the same size changed it only a little.
- Hoffmann et al. (2022): model size and training text should grow together, at about 20 tokens per parameter
for large models.
- Yin and Shen (2018), on word vectors: there is a best size. Too few dimensions cannot express the
differences, too many pick up noise.
- Eldan and Li (2023): on very simple stories, models under 10 million parameters wrote coherent English.
A wider model helped the coherence of a story more than following instructions, where depth mattered more.

No study gives a formula for `d`. Train two sizes and compare the validation loss."""

TIE = """The model uses a token table twice:

```
input    id → row id of E
output   score(i) = W[i] · h
next     p = softmax(score)

E, W: V rows of d numbers
```

Weight tying sets `W = E`: one table both reads and writes tokens.

## On
- Saves `V · d` parameters. In small models this is often a large share of all parameters. Example:
`V = 8,000` and `d = 256` save 2 million.
- Every training example improves the one table from both sides, so rare tokens are learned better.
- Tokens with similar vectors are both read alike and predicted alike.

## Off
- The model can learn different things for reading and for predicting, at the price of `V · d` more parameters.
- Rare tokens get two sets of numbers that each see little training.
- Worth trying only with plenty of data and a model in which the table is a small share.

## What research found
- Press and Wolf (2017): tying improved the perplexity of language models, and halved the size of translation
models without harming quality.
- Inan et al. (2017): the same conclusion, argued from how the output scores are learned.
- Practice differs at large sizes: GPT-2 ties, while several large models such as LLaMA 2 do not.

## Recommendation
Leave it on for small models. The automatic choice does that.

Changing it changes the model, so it has to be trained again."""

CONTEXT = """The number of tokens the model reads at once to predict the next one, also called the context
window. It is the model's whole short-term memory: anything further back does not exist for it.

```
the cat sat [on the mat and] → ?   n = 4
```

While writing, only the last `n` tokens are read. During training the text is cut into pieces of this length.

## What it costs
Each token is compared with every earlier one:

```
time per piece   ∝  n²
time per token   ∝  n
attention memory ∝  batch·heads·n²
```

Doubling the length roughly doubles the time per token and can multiply attention memory by four. The number of
parameters stays the same, except with learned positions (`n · d` more).

## How long
- A token is not a word: subword tokenizers give more than one token for many words, and a character tokenizer
about one per character, so it needs a several times longer context for the same text.
- Short independent records (questions and answers, single sentences): about the length of the longer records.
The "Sequence lengths" chart of the Tokenizer step shows it. More context mostly shows unrelated neighbours.
- Continuous text (books, articles, code): longer helps, since earlier passages matter for what comes next.
- On a laptop: 128 to 512.

For comparison: GPT-1 used 512, GPT-2 1,024 and LLaMA 2 4,096 tokens."""

POSITIONS = """Attention on its own sees a bag of tokens: `dog bites man` and `man bites dog` would look alike.
Positional encoding tells the model where each token stands. Below, `p` is a position, `i` and `j` are two
positions and `d` is the embedding size.

## Sinusoidal
Fixed waves of different speeds are added to the embedding:

```
PE(p, 2k)   = sin( p / 10000^(2k/d) )
PE(p, 2k+1) = cos( p / 10000^(2k/d) )
x = embedding(token) + PE(p)
```

- No parameters.
- Makes sense for: reproducing the original Transformer, or comparing methods.

## Learned
One trainable vector per position is added: `x = embedding(token) + P[p]`.
- Adds `n · d` parameters for a context of `n`.
- Each position is learned separately, and there are none beyond `n`.
- Makes sense for: a fixed short context and reproducing GPT-2 or BERT.

## RoPE (rotary)
Nothing is added to the embedding. Inside each attention head, pairs of numbers of the query `q` and key `k` are
rotated by an angle that grows with the position:

```
angle(p, k) = p · 10000^(−2k/h)
score(i, j) = R(i)q_i · R(j)k_j

R(p): rotation by the angles of p
h: numbers per head
```

- No parameters.
- The score depends on the distance `i − j`, so the model sees how far apart two tokens are, wherever they stand.
- Makes sense for: almost all text and code. Used by LLaMA, Mistral and many current models.

## ALiBi
A penalty that grows with distance is subtracted from the attention score:

```
score(i, j) = q_i·k_j / √h
              − m · (i − j)

h: numbers per head
m = 2^(−8a / heads), slope of
head a = 1, 2, …
```

- No parameters.
- Builds in that near tokens matter more. Heads with small slopes still look far.
- Makes sense for: text where the near past counts most, and models later run on longer input than they were
trained on. Heimgeist always cuts input to the context length, so that second advantage has no effect here.

## What research found
- Vaswani et al. (2017): sinusoidal and learned gave nearly identical results.
- Su et al. (2021): RoPE trained faster and did well on long-text tasks.
- Press et al. (2022): ALiBi, trained on 1,024 tokens, kept its quality at 2,048 and used less memory.
- Kazemnejad et al. (2023): on reasoning tasks with longer inputs than in training, none of the common methods
was reliable, and using no positional encoding did better.

## Recommendation
Keep the automatic choice, RoPE. Differences are usually small for short contexts: data and model size matter
far more."""
