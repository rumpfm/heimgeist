"""The long explanations of the tokenizer step, shown in the assistant column behind "?".

The GUI understands "## " headings, "- " lists, `inline code` and ``` code blocks. They describe what
core/tokenizers does: keep them in step with it.
"""

NORMALISATION = """Normalisation rewrites the text before any token is learned. It is also applied to everything the
model reads later, so the model never sees, and never writes, what normalisation removed."""

LOWERCASE = """Turns every letter into lower case, so `The` and `the` become the same token.

## For
- Fewer different tokens: each one is seen more often, which helps with very little text.

## Against
- The model can never write a capital letter.
- It loses meaning: `US` and `us`, names, German nouns, `String` and `string` in code.

## Recommendation
Leave it off. Consider it only for tiny datasets where capital letters carry no information."""

UNICODE = """The same character can be stored in different ways. To a computer they are different, so without
normalisation they become different tokens and the model learns each one separately.

## The problem
The letter `é` can be one code point or two:

```
é = U+00E9                 (one)
é = e U+0065 + ´ U+0301    (two)
```

Both look identical on screen. Text from different sources (Mac file names, PDFs, web pages) mixes them.

## None
Nothing is changed. Every byte sequence stays as it is.
- Use for source code or data where the exact characters matter.
- Risk: identical looking words become different tokens.

## NFC (recommended)
Composes characters into their one-code-point form. Nothing visible changes.

```
e + ´   →  é
u + ¨   →  ü
ﬁ       →  ﬁ      (unchanged)
x²      →  x²     (unchanged)
```

- Safe for all languages and for code.

## NFKC
Like NFC, and also replaces "compatibility" characters with their plain equivalent. This does change how
text looks, and sometimes what it means.

```
ﬁ     →  fi
Ａ１   →  A1     (full-width)
①     →  1
Ⅳ     →  IV
™     →  TM
…     →  ...
½     →  1⁄2
x²    →  x2     (meaning lost!)
non-breaking space  →  space
```

Quotes such as `“ ”` and dashes such as `–` stay as they are.
- Use for messy scraped, OCR or PDF text in ordinary language.
- Avoid for maths, chemistry, code, or when the model should write these characters.

## Recommendation
Keep NFC. Switch to NFKC only if the "Characters" list in step 1 shows ligatures or full-width look-alikes you
want to get rid of."""

ALGORITHM = """A tokenizer cuts text into pieces from a fixed list, the vocabulary. The model only ever sees the
numbers of those pieces.

## What they all share
The text is first cut into words, single digits, punctuation and spaces. A space stays with the word after
it and is shown as `▁`:

```
"In 2024, hello world!"
→  In ▁2 0 2 4 , ▁hello ▁world !
```

No algorithm glues pieces across these borders. The algorithms differ only in how one word is cut further.

## The trade-off
With `V` = vocabulary size and `d` = embedding size, the token table holds `V × d` numbers. A bigger `V`
gives shorter sequences (more text fits in the context) but a bigger table, and each token is seen less often.

## Characters
Every character is a token. The vocabulary is the characters in your text plus 7 special tokens.
- Best for: tiny datasets, first experiments, seeing how models learn spelling.
- Cost: sequences several times longer than with subwords, so the model sees little context. Vocabulary size
is not used.

## Words
The `V − 4` most frequent words are tokens; everything else is `<unk>` (unknown).

```
coverage = (running words in the vocabulary) / (all running words)
unknown  = 1 − coverage
```

- Best for: teaching and comparison, or very repetitive text with few distinct words.
- Cost: names, typos and new word forms are lost. Poor for German, Finnish or code.

## BPE (byte-pair encoding, recommended)
Start with single characters. Count how often each neighbouring pair `(a, b)` occurs, merge the most frequent
one into a new token, and repeat:

```
pick  argmax over (a,b) of count(a,b)
merges = V − 4 − (number of characters)
```

Example with `low` ×5, `lower` ×2, `newest` ×6:

```
start    l o w · l o w e r · n e w e s t
merge 1  w+e → we   (2 + 6 = 8 times)
merge 2  l+o → lo   (5 + 2 = 7 times)
```

It stops early if no pair occurs at least twice. New text is cut by replaying the merges in the order they
were learned.
- Best for: almost everything. Used by GPT-style and many open models.
- Cost: a word with a character rarer than the minimum frequency gets `<unk>` for that character.

## Byte-level BPE
BPE that starts from the 256 byte values instead of characters. Every text can be written in bytes, so nothing
is ever unknown.
- Best for: code, mixed languages, emoji, unclean web text.
- Cost: 260 tokens are used up before the first merge. A non-English character is 2 to 4 bytes, so such text is
longer until merges have joined them. Use `V ≥ 1,000`.

## WordPiece
Like BPE, but it merges the pair that makes the training words most likely, not the most frequent one:

```
score(a,b) = c(a,b) · ln( c(a,b) · N / (c(a) · c(b)) )
```

`c` is a count and `N` the number of symbols. The logarithm is large when `a` and `b` occur together far more
often than by chance. Pieces that continue a word are marked `##`, and new text is cut by taking the longest
known piece from the left. If a word cannot be built that way, the whole word is `<unk>`.
- Best for: BERT-style work and understanding tasks.
- Cost: less forgiving than BPE with rare characters.

## Unigram
Works the other way round: start with many candidate pieces (up to 12 characters) and remove the useless ones.
Every piece has a probability, and a word is cut in the most probable way:

```
p(x)    = count(x) / sum of all counts
best    = argmax over cuts of  p(x1) · p(x2) · … · p(xk)
loss(x) = count(x) · ( ln p(x) − ln p(best cut without x) )
```

In each round the probabilities are re-estimated and the pieces with the smallest loss are dropped, about a
quarter at a time, until `V` remain.
- Best for: languages with long compounds or no spaces; used by T5 and SentencePiece models.
- Cost: the slowest to train.

## Warnings you may see
Rules of thumb, checked on your text and, after training, on the results:

- Very repetitive text: each different word appears more than 300 times on average.
- Tokens per word or symbol below 1.1: subword pieces are hardly used.
Above 2 (byte-level BPE: 2.5): words are cut very small.
- Unknown tokens above 1% (word tokenizer: 5%).
- More than 10% of the tokens used fewer than 10 times (not checked for byte-level BPE).
- Vocabulary above one token per 100 words and symbols.

## Which one, how large
Start with BPE. Use byte-level BPE for code or many languages. How large the vocabulary should be is explained
behind the "?" of "Vocabulary size"."""

VOCAB_SIZE = """The number of different tokens the model may know, including 7 special tokens.

## Special tokens
Markers that never come from the text itself: Heimgeist inserts them.

```
<pad>         fills up batches of unequal length
<unk>         stands for a piece the tokenizer does not know
<bos> <eos>   start and end of a text; after <eos> the model stops writing
<|user|>      a request begins
<|assistant|> the answer begins
<|end|>       a turn ends
```

The last three mark conversations, as in this training example:

```
<|user|>Name a colour.<|assistant|>Green.<|end|>
```

Every tokenizer contains them, so that a model can later be fine-tuned on conversations. Typing the
characters `<|user|>` gives ordinary pieces (`<|`, `user`, `|>`), never the marker.

## Effect
- Larger: words stay whole more often, so sequences are shorter. But the token table grows
(`V × d` numbers) and each token gets fewer examples.
- Smaller: a compact model and well-trained tokens, but longer sequences.

Training can end with fewer tokens than asked for, if your text has nothing left that is worth merging.

## Two limits
`N` is the number of words and symbols in your training text (shown in the Assistant column).

```
V  ≤  N / 100                        so that tokens are seen often enough
V  ≤  number of different words      more has nothing left to gain
```

The first follows from a finding on translation models: results were best while 95% of the tokens occurred
about 100 times or more (Gowda & May, 2020). It is a ceiling, not a target.

## Starting values
A rule of thumb, lowered to stay within both limits:

```
N under 300,000     2,000
N under 1 million   4,000
N under 5 million   8,000
N under 20 million  16,000
N above             32,000
```

## By algorithm
- BPE, WordPiece, Unigram: the limits and values above. Research gives no separate numbers for WordPiece or
Unigram.
- Byte-level BPE: the same, but 260 tokens are taken before the first learned piece. Use at least 1,000.
- Words: experience only. Choose `V` so that at least 95% of the running words are covered; the check in the
Assistant column shows the unknown share.
- Characters: nothing to choose, the text decides.

## What research found
All of the first three studied translation, not text completion, so take them as a direction.
- Gowda & May (2020): about 8,000 BPE tokens worked well from 30,000 to 1.3 million sentence pairs.
- Sennrich & Zhang (2019): with only 100,000 words of training text, shrinking the vocabulary from 14,000 to
2,000 gave a large gain.
- Ding et al. (2019): on small data, Transformers did best with at most 4,000 BPE merges; 32,000 was clearly
worse.
- Tao et al. (2024): for large language models, the best vocabulary grows with model size and training compute."""

MIN_FREQUENCY = """How often something must occur in the training text to get a token of its own.

## What is counted
- Characters, BPE, WordPiece, Unigram: single characters.
- Words: whole words.
- Byte-level BPE: nothing, every byte has a token, so this setting is hidden.

## What happens to the rest
A character below the limit is not in the vocabulary. Wherever it appears, the model reads `<unk>`, and it
can never write it. In BPE, WordPiece and Unigram, words containing such a character are also left out while
learning pieces.

## Example
Suppose a text has `e` 90,000 times, `q` 40 times and `★` once:

```
minimum 1    e, q, ★ all get a token
minimum 2    ★ becomes <unk>          (default)
minimum 100  q and ★ become <unk>
```

With minimum 100 the word `quiet` is read as `<unk> uiet`.

## What it does not do
It does not limit merged pieces such as `ing`. Those are chosen by the algorithm and must occur at least twice.

## Recommendation
- 2 (default): drops one-off symbols and stray characters.
- 1: keep everything. Good for code, maths, or clean text with rare but real characters.
- 5 to 50: noisy web or OCR text full of odd symbols. Check the count of rare characters in the Assistant column:
it shows exactly which ones you would lose."""

PIECES = """This is the material the tokenizer learns from.

## How it is counted
- Take the training records prepared in step 1 (validation and test are left out).
- Apply the normalisation.
- Cut each record into words, single digits, punctuation and spaces. A space stays with the next word and is
shown as `▁`.
- Add up the pieces of all records.

## Example
```
"In 2024, hello world!"
becomes 9 pieces
In ▁2 0 2 4 , ▁hello ▁world !
```

```
number shown  =  records × average pieces per record
```"""
