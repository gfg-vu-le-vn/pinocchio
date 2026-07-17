Yes. Use **Karpathy’s recipe** as your training process:

> **Do not start by training a fancy model. First inspect data, build the full loop, verify dumb baselines, overfit tiny data, then scale.**

For your project, I recommend this first milestone:

> **Train a tiny GPT-like decoder-only Transformer for English → German translation using task tags.**

Example training format:

```text
<translate_en_de> I love you. <sep> Ich liebe dich. <eos>
```

At inference:

```text
<translate_en_de> I love you. <sep>
```

The model should generate:

```text
Ich liebe dich. <eos>
```

---

# Detailed Plan: Tiny GPT-like English → German Translator



## 0. Success Definition

Your goal is **not** SOTA BLEU.

Your first success is:

- **Data loop works**
- **Tokenizer works**
- **Batching and labels are correct**
- **Loss decreases**
- **Tiny batch can overfit**
- **Model can generate simple German translations**
- **Evaluation catches obvious failures**

Final milestone:

```text
Input:  <translate_en_de> I am hungry. <sep>
Output: Ich bin hungrig.
```

Even if quality is rough, the full system must work.

---



# Phase 1 — Become One With the Data



## Goal

Before touching model code, inspect English-German sentence pairs.

Use a small dataset first:

- OPUS Books English-German
- Multi30k English-German
- Tatoeba English-German
- WMT only later, not first

Start with **1,000–10,000 clean sentence pairs**.

## What to inspect manually

Look at 200–500 examples.

Check:


| Check             | Question                                            |
| ----------------- | --------------------------------------------------- |
| Empty text        | Are any English/German sentences blank?             |
| Language mismatch | Is English really English and German really German? |
| Length            | Are some sentences extremely long?                  |
| Duplicates        | Are many examples repeated?                         |
| Encoding          | Any broken characters?                              |
| Alignment         | Does German actually translate the English?         |
| Noise             | HTML, weird symbols, bad punctuation?               |
| Case              | Should you lowercase or preserve case?              |




## Data report to produce

Create a small `data_report.md`:

```text
Dataset: Multi30k / OPUS / custom
Pairs inspected: 300
Total pairs: 10,000
Removed empty pairs: X
Removed too-long pairs: Y
Duplicate rate: Z%
Max source length: ...
Max target length: ...
Decision: use max sequence length = 128
```



## First data filter

Use simple rules:

```python
keep if:
- english length > 0
- german length > 0
- english tokens <= 64
- german tokens <= 64
- combined tokens <= 128
- no obvious corrupted text
```

Do **not** over-clean yet.

---



# Phase 2 — Choose Training Format

Because you want a **GPT-like decoder-only model**, use one continuous sequence.

## Training example

```text
<translate_en_de> The cat is sleeping. <sep> Die Katze schläft. <eos>
```

The model predicts the next token at every position.

## Important label masking choice

You have two options.

### Option A — Predict all tokens

The model predicts everything:

```text
<translate_en_de> The cat is sleeping. <sep> Die Katze schläft. <eos>
```

This is simpler, but the model spends loss on copying the prompt too.

### Option B — Only compute loss after `<sep>`

Better for translation.

Prompt part:

```text
<translate_en_de> The cat is sleeping. <sep>
```

Target part:

```text
Die Katze schläft. <eos>
```

Loss is only computed on German tokens.

Use labels like:

```text
input_ids:   <translate> The cat is sleeping <sep> Die Katze schläft <eos>
labels:      -100       -100 ...           -100  Die Katze schläft <eos>
```

I recommend **Option B**.

---



# Phase 3 — Tokenizer

For the first version, do not build your own tokenizer.

Use the **GPT-2 tokenizer first**.

This repo currently follows the GPT-2 tokenizer path:

- load `GPT2TokenizerFast`
- add translation special tokens
- build Option B decoder-only examples
- mask labels before `<sep>` with `-100`
- optionally pad tokenized examples to `block_size`

SentencePiece can come later as a tokenizer experiment. Do not switch tokenizers
until the full GPT-2-tokenizer training loop can overfit tiny data.

GPT-2 base vocabulary size is about:

```text
vocab_size = 50,257 before added special tokens
```

Special tokens:

```text
<pad>
<bos>
<eos>
<sep>
<translate_en_de>
```



## Tokenizer checks

Before model training, verify:

```python
from reproduce_attention_is_all_you_need.src.training_format import (
    build_translation_text,
    load_gpt2_translation_tokenizer,
    tokenize_option_b_example,
)

text = "<translate_en_de> I love you. <sep> Ich liebe dich. <eos>"
tokenizer = load_gpt2_translation_tokenizer(local_files_only=True)
ids = tokenizer.encode(text, add_special_tokens=False)
decoded = tokenizer.decode(ids)
print(decoded)

example = build_translation_text("I love you.", "Ich liebe dich.")
item = tokenize_option_b_example(
    example,
    tokenizer,
    block_size=128,
    pad_token_id=tokenizer.pad_token_id,
)
print(item.prompt_length, item.target_length)
print(item.labels[: item.prompt_length])
```

Check:

- Special tokens preserved
- German characters work: `ä`, `ö`, `ü`, `ß`
- Encode/decode round trip is acceptable
- Sequence lengths are reasonable
- Labels before `<sep>` are `-100`
- Padding labels are `-100`
- The model embedding table is resized after adding tokenizer tokens:

```python
model.resize_token_embeddings(len(tokenizer))
```

Current processed GPT-2-tokenized artifact:

```text
data/processed/multi30k_train_10k.gpt2_option_b.jsonl
```

---



# Phase 4 — Build Dataset and Batch

Each item should return:

```python
{
  "input_ids": tensor([...]),
  "labels": tensor([...]),
  "attention_mask": tensor([...])
}
```



## Example

Text:

```text
<translate_en_de> I love you. <sep> Ich liebe dich. <eos>
```

Input tokens:

```text
[<translate_en_de>, I, love, you, ., <sep>, Ich, liebe, dich, ., <eos>]
```

Labels:

```text
[-100, -100, -100, -100, -100, -100, Ich, liebe, dich, ., <eos>]
```

Then shift internally for causal LM loss.

## Batch checks

Print one decoded batch **immediately before the model**.

This is Karpathy’s “visualize just before the net.”

For every batch, inspect:

```text
input_ids decoded:
<translate_en_de> I love you. <sep> Ich liebe dich. <eos>

labels decoded:
[ignored ignored ignored ignored ignored ignored] Ich liebe dich. <eos>
```

If this is wrong, stop.

---



# Phase 5 — Dumb Baselines

Before Transformer training, create simple baselines.

## Baseline 1 — Empty output

Always output:

```text
<eos>
```

Expected:

- Very bad translation
- Helps confirm evaluation works



## Baseline 2 — Copy source

Input:

```text
I love you.
```

Output:

```text
I love you.
```

Expected:

- Should fail German-language checks
- Useful because GPT-like models may copy source early



## Baseline 3 — Dictionary/lookup over tiny set

For 20 examples, memorize exact translations.

Expected:

- Perfect on seen examples
- Bad on unseen examples

These baselines tell you whether your evaluation harness is meaningful.

---



# Phase 6 — Tiny Model Architecture

Start very small.

## Tiny GPT config

```python
vocab_size = tokenizer.vocab_size
block_size = 128

n_layer = 2
n_head = 2
n_embd = 128
dropout = 0.0
bias = False
```

Approximate goal:

```text
1M–5M parameters
```

Implemented in `src/model.py` as `TinyGPT` and `TinyGPTConfig`. The model
accepts the `input_ids`, `labels`, and `attention_mask` produced in Phase 4;
it applies the causal shift internally and ignores `-100` labels. Token and
LM-head weights are tied. With GPT-2's roughly 50k-token vocabulary, this
exact 128-dimensional configuration has about 6.8M parameters, because the
vocabulary embedding alone is large; a smaller vocabulary is needed to stay
within the 1M–5M target.

Use:

- Token embedding
- Positional embedding
- Causal self-attention
- MLP
- LayerNorm
- Residual connections
- LM head



## Do not add yet

At first, avoid:

- Dropout
- Data augmentation
- LR scheduler complexity
- Beam search
- Massive dataset
- Mixed precision debugging complexity
- Distributed training

First version should be boring and debuggable.

---



# Phase 7 — Verify Loss at Initialization

This is critical.

At random initialization, expected loss is roughly:

```text
-log(1 / vocab_size) = log(vocab_size)
```

If vocab size is 8,000:

```text
initial loss ≈ log(8000) ≈ 8.99
```

If your initial loss is wildly different, inspect:

- Label masking
- Shifted labels
- Vocabulary size
- Padding handling
- Loss reduction
- Logits shape

Expected:

```text
Initial loss: around `log(vocab_size)`.  With the GPT-2 tokenizer used in
this project, the base 50,257 tokens plus five added translation tokens give
`vocab_size = 50,262`, so the expected initial loss is about `10.83`.
```

The check recorded in `reports/initial_loss_check.txt` uses a 32-example
tokenized training batch and verifies the shifted, target-only loss rather
than an unmasked token average.

---



# Phase 8 — Overfit 2 Examples

This is the most important first training experiment.

Use only 2 sentence pairs:

```text
I love you. → Ich liebe dich.
Good morning. → Guten Morgen.
```

Train until near-zero loss.

## Settings

```python
batch_size = 2
learning_rate = 3e-4
optimizer = AdamW
weight_decay = 0.0
dropout = 0.0
max_steps = 1000–5000
```



## Success gate

The model should generate:

```text
<translate_en_de> I love you. <sep>
Ich liebe dich. <eos>
```

And:

```text
<translate_en_de> Good morning. <sep>
Guten Morgen. <eos>
```

If it cannot overfit 2 examples, do **not** continue.

Likely bugs:


| Symptom                         | Likely problem                                 |
| ------------------------------- | ---------------------------------------------- |
| Loss does not decrease          | Learning rate, labels, optimizer, model wiring |
| Generates English source        | Loss mask or data format issue                 |
| Generates nothing               | EOS/padding/decoding issue                     |
| Repeats forever                 | Missing EOS, bad stopping rule                 |
| Loss low but output wrong       | Label shift or generation bug                  |
| Good train loss, garbage output | Inference prompt mismatch                      |


---



# Phase 9 — Overfit 100 Examples

After 2 examples work, use 100 examples.

Goal:

```text
Model memorizes the tiny dataset.
```

Settings:

```python
n_layer = 4
n_head = 4
n_embd = 256
batch_size = 16
learning_rate = 3e-4
dropout = 0.0
weight_decay = 0.0
```

Success:

- Training loss drops strongly
- Seen examples translate well
- Generated outputs look German
- No source copying on training examples

Generate fixed examples every N steps:

```text
I love you.
Where is the train station?
This is my house.
Thank you very much.
```

Track prediction dynamics.

---



# Phase 10 — Train Small Real Run

Now use 5,000–50,000 pairs.

## Suggested first real config

```python
block_size = 128
vocab_size = 8000 or 16000

n_layer = 4
n_head = 4
n_embd = 256
dropout = 0.1

batch_size = 32 or 64
learning_rate = 3e-4
weight_decay = 0.1
max_steps = 10,000–50,000
```

Use train/validation split:

```text
train: 90%
valid: 5%
test: 5%
```

Keep a fixed validation set.

---



# Phase 11 — Evaluation Harness

Do not rely only on loss.

Create automatic checks.

## Translation checks

For each generated output:


| Check                         | Meaning                                   |
| ----------------------------- | ----------------------------------------- |
| Non-empty                     | Did it generate anything?                 |
| Stops with EOS                | Does decoding terminate?                  |
| No special-token leakage      | No `<sep>`, `<pad>`, etc. in final answer |
| Not source copy               | Output should not equal English input     |
| German character/token signal | Some German-looking output                |
| Length sanity                 | Output not 0 tokens or 5x source length   |
| Repetition                    | No endless repeated words                 |
| Exact match on tiny set       | For overfit experiments only              |




## Human review set

Create 30 fixed examples.

For each training run, save:

```text
source English
reference German
model output
error category
```

Error categories:

```text
GOOD
PARTIAL
SOURCE_COPY
EMPTY
REPEATED
WRONG_LANGUAGE
GRAMMAR_BAD
MEANING_WRONG
SPECIAL_TOKEN_LEAK
```

---



# Phase 12 — Debugging Checklist

When training fails, debug in this order.

## 1. Data

Check decoded examples before model:

```text
Is source correct?
Is target correct?
Is German after <sep>?
Are labels ignored before <sep>?
```



## 2. Loss

Check initial loss:

```text
Should be around log(vocab_size)
```

Check whether loss can overfit 2 examples.

## 3. Masking

For GPT-like decoder-only model, causal mask must prevent future token access.

Debug:

```text
Position t can only attend to positions <= t
```



## 4. Label shift

Make sure the model predicts the next token, not the current token.

Common bug:

```text
input:  A B C
label:  A B C
```

Correct causal LM behavior:

```text
input:  A B C
target: B C D
```



## 5. Generation prompt

Training prompt and inference prompt must match.

Training:

```text
<translate_en_de> I love you. <sep> Ich liebe dich. <eos>
```

Inference:

```text
<translate_en_de> I love you. <sep>
```

Do not include fake target during inference.

---



# Phase 13 — Regularize Only After Overfitting Works

Only regularize after the model can overfit.

Try in this order:

1. **More clean data**
2. **Dropout**
3. **Weight decay**
4. **Smaller model**
5. **Early stopping**
6. **Better tokenizer**
7. **Longer training**

Do **not** tune too early.

---



# Phase 14 — Scaling Plan

Scale one thing at a time.

## Run A — Tiny sanity

```text
2 examples
2 layers
128 dim
Goal: overfit
```



## Run B — Small memorization

```text
100 examples
4 layers
256 dim
Goal: memorize
```



## Run C — Small real training

```text
10k examples
4 layers
256 dim
Goal: useful rough translations
```



## Run D — Better real training

```text
50k–100k examples
6 layers
384 dim
Goal: cleaner translations
```



## Run E — Larger experiment

```text
100k+ examples
8 layers
512 dim
Goal: evaluate scaling behavior
```

Change only one major variable per run:

- data size
- model size
- tokenizer
- learning rate
- sequence length

Never change all at once.

---



# Recommended Project Structure

```text
tiny-gpt-translate/
  data/
    raw/
    processed/
    samples/
  tokenizer/
    train_tokenizer.py
    tokenizer.model
  src/
    model.py
    dataset.py
    train.py
    generate.py
    evaluate.py
    config.py
  reports/
    data_report.md
    eval_report.md
    run_notes.md
  checkpoints/
  notebooks/
    inspect_data.ipynb
```

---



# Minimal Training Checklist

Before first real training run, every item must pass:

```text
[ ] I manually inspected 200+ sentence pairs
[ ] I wrote a data report
[ ] Tokenizer encode/decode works
[ ] Special tokens are preserved
[ ] Batch decoding looks correct
[ ] Labels before <sep> are masked with -100
[ ] Initial loss is near log(vocab_size)
[ ] Model can overfit 2 examples
[ ] Model can overfit 100 examples
[ ] Generation works from prompt only
[ ] Evaluation catches empty output
[ ] Evaluation catches source copying
[ ] Checkpoint save/load works
[ ] Fixed seed works
[ ] Run config is saved
```

---



# Your First 7-Day Execution Plan



## Day 1 — Data inspection

- Download 1 small English-German dataset
- Inspect 200–500 pairs
- Remove obvious bad examples
- Write `data_report.md`

Output:

```text
clean_train.jsonl
clean_valid.jsonl
data_report.md
```



## Day 2 — Tokenizer

- Use GPT-2 tokenizer first
- Add `<pad>`, `<bos>`, `<eos>`, `<sep>`, `<translate_en_de>`
- Test encode/decode
- Measure sequence lengths
- Write GPT-2 Option B tokenized JSONL

Output:

```text
multi30k_train_10k.gpt2_option_b.jsonl
tokenizer_report.md
```



## Day 3 — Dataset and batching

- Build dataset class
- Build collate function
- Create input IDs, labels, attention masks
- Print decoded batch before model

Output:

```text
dataset.py
batch_debug.txt
```



## Day 4 — Tiny GPT model

- Implement decoder-only Transformer
- Forward pass works
- Loss computes
- Initial loss ≈ `log(vocab_size)`

Output:

```text
model.py
initial_loss_check.txt
```



## Day 5 — Overfit 2 examples

- Train on 2 examples
- Loss should approach near-zero
- Generate from prompt

Output:

```text
overfit_2_report.md
checkpoint_overfit_2.pt
```



## Day 6 — Overfit 100 examples

- Train on 100 examples
- Track loss
- Generate fixed examples
- Identify bugs

Output:

```text
overfit_100_report.md
samples_overfit_100.txt
```



## Day 7 — Small real run

- Train on 5k–10k examples
- Save checkpoint
- Run evaluation harness
- Review 30 examples manually

Output:

```text
small_run_eval.md
samples_small_run.txt
checkpoint_small_run.pt
```

---



# The Key Rule

For every stage, use this gate:

```text
If this simple version does not work, do not scale.
Debug first.
```

Your immediate next action should be:

> Build **Phase 4 — Dataset and Batch** for the existing GPT-2 Option B JSONL.

That means implementing the dataset/collate path, printing one decoded batch,
and verifying `input_ids`, `labels`, and `attention_mask` before any model code.

After that, build the **2-example overfit pipeline** for
`<translate_en_de> English <sep> German <eos>`.

That is the fastest path from “I read the paper” to “I actually understand Transformer training.”