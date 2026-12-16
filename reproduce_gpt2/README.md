# GPT-2 — Language Models are Unsupervised Multitask Learners

Next milestone after `reproduce_gpt1`. Builds directly on its decoder-only
Transformer, but changes the research question: instead of supervised
fine-tuning for each downstream task, test whether a larger language model
trained on a broad text corpus can perform tasks directly from text prompts.

The process follows the same Karpathy-style flow as `reproduce_gpt1`:
become one with the data, verify every stage, overfit before scaling, establish
a dumb baseline, and change one variable at a time.

Paper: `papers/gpt2_unsupervised_multitask_learners.pdf`.

## Status (2026-09-28)

**Pretraining and Phases 1–12 are complete, with two exceptions: Phase 9 was
removed by decision, and Phase 1's manual read was never done. Phases 13–17 were
not run.** Ten models were trained on repaired OpenWebText (8.86B tokens
available), and all but the full-corpus Loop 1 checkpoint were evaluated on CBT,
LAMBADA and Winograd with the same frozen protocol.
The scaling question moved on from the original loop plan: after Loop 4 the
queue became a Chinchilla/LLaMA compute-allocation experiment (see Phase 18).

### Success definition — outcome

| Criterion | Result |
|---|---|
| Raw text → byte-level BPE → next-token batches | ✅ 8,856,415,506 train tokens, shift-by-one verified |
| Correct causal mask | ✅ probability above the diagonal exactly 0; future token cannot change earlier logits |
| Initial loss ≈ log(vocab) | ✅ 11.027 vs 10.825 expected, within the 0.5 tolerance (n_embd 1024, block 1024) |
| One batch overfits | ✅ loss 0.0247, greedy accuracy 99.07% |
| Real run lowers held-out loss | ✅ perplexity 24,495 → 27.81 across the ladder |
| Checkpoint reload is exact | ✅ max logit difference 0.0 |
| Beats unigram/bigram baseline | ✅ at matched data (Loop 1: 389.5 vs bigram 473.0) |
| Zero-shot downstream behaviour | ✅ CBT, LAMBADA, Winograd, no parameter updates |
| Contamination checks | ❌ Phase 17 not run |

### Headline results

| Finding | Evidence |
|---|---|
| **Data dominates at small D/N.** | 4-layer model, 10M → 100M tokens: perplexity 389.5 → 70.4 (5.5×) |
| **Depth steps looked weak because they lowered D/N.** | 4L→6L at 100M tokens: only 9.7% better, D/N 0.97 → 0.78 |
| **Chinchilla's allocation claim holds at fixed compute.** | 6.11e17 FLOPs: 128M × 0.80B beats 204M × 0.50B, 32.48 vs 33.68 |
| **Optimum sits near D/N ≈ 6, not 20.** | Winner at *both* compute budgets has D/N ≈ 6.2; GPT-2 itself is ≈ 6.5 |
| **D/N = 100 with a 2-layer model is worst.** | 2.35× more compute than the sweep, perplexity 34.75 vs 27.81 |
| **Downstream agrees with perplexity.** | Best model (sweepB): CBT-CN 79.4%, LAMBADA 22.0% / 30.2% filtered |
| **Winograd never leaves chance.** | Best 56.4% on 273 examples; 58.5% is the smallest detectable accuracy |

Best checkpoint: `checkpoints/sweepB_full_best.pt` — 12 layers, 203.7M
parameters, 1.26B tokens, validation perplexity 27.81. Full tables in Phase 18.

---

## 0. Success Definition

Not reproducing the 1.5B model or claiming the paper's scores. First success is:

- Raw text → byte-level BPE → fixed-length next-token batches works
- GPT-2-style decoder-only Transformer uses a correct causal mask
- Initial loss is close to `log(vocab_size)`
- One tiny batch can overfit to near-zero loss
- A small real pretraining run lowers held-out language-model loss
- Saved checkpoint reloads with identical logits
- The checkpoint beats a unigram or bigram baseline on held-out text
- At least one downstream behavior is evaluated without parameter updates

Final milestone:

```text
Pretrain several controlled GPT-2-style decoder-only Transformers on a
repaired web-like corpus, show that held-out language-model performance
improves with model/data scale, and measure selected zero-shot behaviors
with fixed prompts and contamination checks.
```

This is a **mechanism-faithful reproduction**, not an exact reproduction.
The paper's 40 GB WebText snapshot was not released, and this machine has one
RTX 2080 Ti with 11 GB VRAM. The original 1.542B-parameter run is a reference
ceiling, not a local training target.

---

## 0.5 Global Scaling Loops

Every phase below gets exercised at the smallest loop first. A later loop may
start only after the previous loop's data, loss, checkpoint, and evaluation
gates pass. Change one major factor per loop whenever possible.

| Loop | Model tier | Pretraining data | Target tokens | Windows | Wall clock | Purpose |
|---|---|---|---:|---:|---:|---|
| 1 | tiny | tiny slice | 10M | 9,766 | ~4 min | Prove the pipeline and get a first real signal |
| 2 | tiny | small stream | 100M | 97,656 | ~43 min | Controlled data-scale comparison |
| 3 | small | same Loop 2 stream | 100M | 97,656 | ~43 min | Controlled depth-scale comparison |
| 4 | small | medium stream | 500M | 488,281 | ~3.6 h | Second data-scale comparison |
| 5 | 117M-like | same Loop 4 stream | 500M | 488,281 | ~7.0 h | Controlled depth-scale comparison |
| **6** | 117M-like | **repaired corpus** | **2B** | 1,953,125 | **~28 h** | First large run at this depth |
| **7** | medium-like | **same stream, same budget** | **2B** | 1,953,125 | **~46.8 h** | Top depth rung; equal tokens to Loop 6 |

**Budgets revised 2026-09-22, forced by block_size = 1024.** The previous table
was written when tiers used 128- to 256-token contexts. At 1024 the old Loop 1
budget of ~50k tokens is **49 non-overlapping windows** -- far too few to train
anything, and its loss curve would be noise. Every budget below is now stated in
*windows* as well as tokens, because windows are what the optimizer actually
sees and tokens alone hide a 8x change in that number when context changes.

**Loop 6 no longer consumes the whole corpus.** The repaired corpus holds ~9B
tokens, but one pass at the 117M-like tier costs 126 h and at medium-like 210 h
-- 14 days for the pair. 2B tokens each costs 3.1 days, which is the largest
budget that fits a reasonable schedule. The corpus is therefore larger than the
budget, and Loops 6 and 7 read a deterministic 2B-token prefix of the same
stream rather than the whole thing.

| Equal budget for Loops 6+7 | Wall clock |
|---:|---:|
| 9B (full corpus, one pass) | 14.0 days |
| 5B | 7.8 days |
| **2B (chosen)** | **3.1 days** |
| 1B | 1.6 days |

If the schedule allows more, raise **both** loops together. Giving the deeper
model fewer tokens than the shallower one would make the depth comparison
uninterpretable, which is the one economy not available here.

Loop 5.5 (schedule rehearsal) is retained but folded into Loop 5: at 1024
context, Loop 5 is already a 7-hour run on the same model and corpus family as
Loop 6, so it serves the rehearsal purpose without a separate rung. Its numbers
still carry no scaling claim.

Wall clock is derived from measured throughput at block_size 1024
(`reports/phase_00_compute_envelope.md`): tiny 38,662 tok/s, small 38,452,
117M-like 19,824, medium-like 11,863. Training steps only -- add data loading,
evaluation and checkpointing on top.

Do not label a run by intention. Record the exact model, retained training
tokens, optimizer updates, effective batch size, and selected checkpoint. That
record is authoritative if execution differs from this table.

### As executed (authoritative)

Loops 1–4 ran as planned. **Loops 5–7 did not**: once Loop 3 showed that a depth
step lowered tokens-per-parameter (D/N), the remaining budget was re-spent on a
controlled compute-allocation experiment. The original Loop 7 (24 layers, 2B
tokens, D/N 5.6) would have spent 50 GPU-hours making D/N worse at exactly the
rung meant to answer the capacity question.

| Run | Layers | N | D | D/N | FLOPs (6ND) | Purpose |
|---|---:|---:|---:|---:|---:|---|
| Loop 1 | 4 | 102.9M | 10M | 0.10 | 6.2e15 | pipeline proof |
| Loop 2 | 4 | 102.9M | 100M | 0.97 | 6.2e16 | data scale vs Loop 1 |
| Loop 3 | 6 | 128.1M | 100M | 0.78 | 7.7e16 | depth vs Loop 2 |
| Loop 4 | 6 | 128.1M | 500M | 3.90 | 3.8e17 | data scale vs Loop 3 |
| loop4c | 6 | 128.1M | 795M | 6.21 | 6.1e17 | ⎱ iso-compute pair A |
| loop5 | 12 | 203.7M | 500M | 2.45 | 6.1e17 | ⎰ |
| loop4b | 6 | 128.1M | 2.00B | 15.61 | 1.5e18 | ⎱ iso-compute sweep |
| sweepB | 12 | 203.7M | 1.26B | 6.19 | 1.5e18 | ⎰ |
| llama_2L | 2 | 77.7M | 7.77B | 100 | 3.6e18 | LLaMA-style over-training |

`sweepC` (24 layers, 0.72B tokens, D/N 2.03) was the third sweep point. It OOMed
at step 0, was relaunched with gradient checkpointing, and was then stopped by
decision: pair A already covers the low-D/N side. A partial checkpoint
`checkpoints/sweepC_full_best.pt` exists and has **no** training report — do not
treat it as a finished run.

**Model tiers:**

| Tier | n_layer | n_head | n_embd | block_size | Parameters |
|---|---:|---:|---:|---:|---:|
| (LLaMA arm) | 2 | 8 | 1024 | 1024 | 77.7M |
| tiny | 4 | 4 | 1024 | 1024 | 102.9M |
| small | 6 | 8 | 1024 | 1024 | 128.1M |
| 117M-like | 12 | 16 | 1024 | 1024 | 203.7M |
| medium-like | 24 | 16 | 1024 | 1024 | 354.8M |

**Width and context are fixed across all tiers (decisions, 2026-09-22):
n_embd = 1024, block_size = 1024.** Consequences:

1. **The ladder scales by depth alone.** Only n_layer moves, so capacity claims
   here are *depth*-scaling claims. That is one variable at a time — cleaner
   than the paper, whose four models scale width and depth together — but it
   is a different variable than the paper's.
2. **n_head changed on two tiers**, because n_embd must divide by n_head:
   `small` 6 → 8 and `117M-like` 12 → 16.
3. **Context is uniform at the paper's 1024.** At block_size 128 the CBT
   evaluation had been discarding 62% of each example's context. Measured at
   1024: 0 of 5,153 LAMBADA and 0 of 4,000 CBT examples need truncation.

The tier names are kept for continuity with existing reports only: `tiny` is
102.9M parameters and `117M-like` is 203.7M. The parameter column is
authoritative, not the name.

The paper's four models are reference configurations:

| Paper model | Parameters | Layers | n_embd |
|---|---:|---:|---:|
| smallest | 117M | 12 | 768 |
| medium | 345M | 24 | 1024 |
| large | 762M | 36 | 1280 |
| GPT-2 | 1.542B | 48 | 1600 |

All paper models use a 1,024-token context. The paper's global batch size is
512 sequences (524,288 tokens); local runs use 16,384–32,768 tokens per update,
recorded per run as `effective_batch_tokens`.

### Local compute envelope

One RTX 2080 Ti, 10.56 GiB usable, sm_75 (Turing). Full measurements, including
every OOM, are in `reports/phase_00_compute_envelope.md`. Findings that shaped
the runs:

1. **fp16 autocast, never bf16.** `torch.cuda.is_bf16_supported()` returns
   `True`, but Turing emulates bf16: 2,058 tok/s against fp16's 9,736 — slower
   than plain fp32. Every run uses fp16 with a `GradScaler`, and loss-scale
   overflows are counted: under 0.04% of optimizer steps skipped in every run
   (worst: llama_2L, 88 of 237,139).
2. **AdamW costs 16 bytes per parameter** before any activations. At 774M
   parameters that is 12.4 GB, so the paper's 762M model OOMs at batch 1 on
   this card and fits only by switching optimizer. 1.542B does not fit at all.
3. **Allocator fragmentation matters.** Every measurement assumes
   `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; without it about 1.5 GiB
   is lost to fragmentation, which is what OOMed Loop 1's first launch.
4. **24 layers needs gradient checkpointing** (`--grad-ckpt`). Checkpointing
   is verified numerically equivalent by `tests/test_model.py`.

Measured steady-state throughput in real training runs at block_size 1024:
2L ≈ 59,600 tok/s, tiny ≈ 37,000, small ≈ 38,000, 117M-like ≈ 23,000.
medium-like with checkpointing was never measured at steady state (sweepC
was stopped after its first step).

**Pretraining-corpus tiers:**

| Tier | Corpus | Tokens | Definition |
|---|---|---:|---|
| tiny | deterministic diagnostic slice | ~50k | first N repaired documents, fixed order |
| small | cleaned stream | ~2M | deterministic subset of the repaired artifact |
| medium | cleaned stream | ~20M | deterministic subset of the repaired artifact |
| rehearsal | schedule-rehearsal slice | ~500M | deterministic subset of the repaired artifact |
| real local | **full repaired substitute corpus** | ~9B | every retained document of OpenWebText |

WebText used slightly over 8 million documents from 45 million Reddit links
with at least 3 karma, totaling about 40 GB after cleaning and deduplication.
Wikipedia was removed and the link cutoff was December 2017. A substitute
corpus must be called a substitute; do not call it WebText.

### Corpus decision (revised 2026-09-21)

The substitute is **OpenWebText** (Gokaslan & Cohen 2019), Zenodo record
`3834942`, `openwebtext.tar.xz`, 12.88 GB compressed / ~38 GB of text,
~8M documents, ~9B GPT-2 BPE tokens.

It is a substitute and never WebText — the original was never released — but it
is the closest one available, because it reproduces WebText's *mechanism*
rather than approximating its output:

| | WebText (paper) | OpenWebText (ours) | FineWeb-Edu (rejected) |
|---|---|---|---|
| Quality signal | Reddit karma >= 3 | **Reddit karma >= 3** | model-scored educational value |
| Source | outbound Reddit links | **outbound Reddit links** | CommonCrawl |
| Scale | 8M docs, 40 GB | ~8M docs, ~38 GB | 10B-token sample |

An earlier revision of this file chose FineWeb-Edu. That was wrong on the axis
that matters: its educational-value classifier keeps expository prose and
discards the "or just funny" half of the karma signal, so the retained document
mix differs from WebText's by construction. OpenWebText keeps the mechanism and
therefore the mix. It is also reachable from this network, which FineWeb-Edu is
not.

Still to verify in Phase 1, not assumed: whether OpenWebText removed Wikipedia
as the paper did. If it did not, the Phase 9 WikiText evaluations are
contaminated and must carry the Phase 17 overlap measurement.

### What this paper needs, and what it does not

GPT-2 trains on WebText **only**. Everything else is evaluation. In particular
**BookCorpus is not part of this reproduction** — it is GPT-1's pretraining
corpus, and §2.1 explicitly rejects single-domain corpora ("news articles,
Wikipedia, or fiction books"). Training on it would reproduce the position the
paper argues against. It stays in `reproduce_gpt1`.

| Role | Dataset | Status |
|---|---|---|
| Pretraining | OpenWebText | downloading |
| Phase 9 test | WikiText-2, WikiText-103 | **on disk** (from `reproduce_gpt1`) |
| Phase 9 test | Penn Treebank, enwik8, text8, 1BW | not yet fetched |
| Phase 10 | Children's Book Test | not yet fetched |
| Phase 11 | LAMBADA | not yet fetched |
| Phase 12 | Winograd Schema Challenge (273) | not yet fetched |
| Phase 13 | CoQA | not yet fetched |
| Phase 14 | CNN/Daily Mail | not yet fetched |
| Phase 15 | WMT-14 En-Fr | not yet fetched |
| Phase 16 | Natural Questions | not yet fetched |

---|---|---|
| Quality signal | Reddit karma >= 3 (human curation by proxy) | model-scored educational value |
| Source | 45M outbound Reddit links, cutoff Dec 2017 | CommonCrawl |
| Wikipedia | explicitly removed | not removed |

Consequences to carry into every later report: absolute perplexities are not
comparable with the paper's; the retained document mix is *more* uniformly
expository than WebText's, which plausibly helps Phase 13/14 and hurts the
conversational and informal registers; and because Wikipedia is not removed,
the WikiText-2/WikiText-103 evaluations in Phase 9 are **not** clean zero-shot
transfer and must be reported with the Phase 17 overlap measurement attached.

---

## Phase 1 — Become One With the Data

Start much smaller than WebText. Inspect 200–500 lines manually before writing
tokenizer or model code.

| Check | Question |
|---|---|
| Encoding | Are there broken characters or mixed encodings? |
| Markup | Is HTML, Markdown, navigation, or code mixed into prose? |
| Boilerplate | Are cookie notices, licenses, or menus repeated? |
| Duplicates | Are lines, paragraphs, or whole documents repeated? |
| Language | Is the retained language actually the intended language? |
| Length | What are the document and line-length distributions? |
| Quality | Do samples resemble readable documents or scraped fragments? |

Write `reports/phase_01_data_report.md` with corpus source, license, download
date, hashes, raw size, document count, examples, and observed failure modes.

Before downloading, verify that the HDD is mounted and writable:

```bash
lsblk -o NAME,FSTYPE,SIZE,LABEL,MOUNTPOINT
test -d /media/vule/data/pinocchio
test -w /media/vule/data/pinocchio
```

If `/dev/sda1` has no mountpoint:

```bash
udisksctl mount -b /dev/sda1
```

---

## Phase 1.5 — Data Repair

Apply Phase 1 findings before tokenization:

- normalize recoverable encoding errors;
- extract real document text from markup;
- remove empty, corrupt, and boilerplate-only records;
- record language filtering rather than silently discarding documents;
- deduplicate exact documents first;
- measure near-duplicate text before choosing a fuzzy threshold; and
- split by document before constructing token windows.

Run repair once on the largest raw corpus. Smaller tiers are deterministic
subsets of the same repaired artifact, never independently repaired variants.
Write `reports/phase_01_5_data_repair.md` with removed-by-reason counts and
before/after hashes.

---

## Phase 2 — Byte-Level BPE Tokenizer

GPT-2 uses byte-level byte pair encoding as a middle ground between character
and word tokenization:

- every UTF-8 byte sequence is representable;
- common byte sequences become single tokens;
- uncommon words fall back to smaller reusable pieces; and
- there is no ordinary unknown-word token.

For Loop 1, reuse the published GPT-2 tokenizer so model/data bugs are not mixed
with tokenizer-training bugs. Reproducing GPT-2's BPE training procedure is a
later controlled layer.

The paper's vocabulary size is 50,257. Its BPE prevents merges across character
categories, with a space-handling exception, so vocabulary capacity is not
wasted on many punctuation variants of the same word.

Required tests:

```text
decode(encode(text)) == text
decode(encode(non_ascii_text)) == non_ascii_text
all byte values 0..255 survive a byte-level round trip
document boundary token is preserved
```

Print token IDs, token pieces, and decoded text for several inspected documents
before creating training shards.

---

## Phase 3 — Build Pretraining Dataset and Batches

GPT-2 uses plain causal next-token prediction:

```text
tokens: [t0, t1, t2, ..., tN]
input:  [t0, t1, ..., t(N-1)]
target: [t1, t2, ..., tN]
```

Chunk documents into fixed-length windows without allowing validation content
to leak into training. Decide explicitly whether short documents are packed
together and where end-of-document tokens appear.

For one real batch, print:

- tensor shapes and dtypes;
- decoded input and target;
- the first and last target alignment;
- document-boundary locations; and
- the source split and document IDs.

Every target must be the input shifted by exactly one token.

---

## Phase 4 — Dumb Baselines

Measure these on the same validation tokens used for the Transformer:

1. **Uniform baseline:** expected cross-entropy `log(vocab_size)`.
2. **Unigram baseline:** probability depends only on token frequency.
3. **Bigram baseline:** probability depends only on the previous token.

Perplexity is:

```text
perplexity = exp(mean next-token cross-entropy)
```

Perplexity comparisons are valid only when tokenization and prediction units
match. The paper sometimes reports per-word, per-character, or per-byte values
because benchmark tokenizations differ.

---

## Phase 5 — Tiny GPT-2 Model

Reuse the decoder-only Transformer knowledge from `reproduce_gpt1`, then make
the GPT-2 changes explicit:

- learned token and positional embeddings;
- masked multi-head self-attention;
- pre-layer normalization in each sub-block;
- an additional layer normalization after the final block;
- residual connections around attention and MLP;
- GELU activation and 4× hidden-size MLP; and
- residual-path initialization scaled by model depth.

The block computes:

```text
a = x + causal_attention(layer_norm(x))
y = a + mlp(layer_norm(a))
```

Then:

```text
logits = language_model_head(final_layer_norm(y))
```

Start with:

```python
vocab_size = 50_257
block_size = 128
n_layer = 4
n_head = 4
n_embd = 256
```

Document whether input/output embeddings are tied. Do not silently inherit a
choice from a library implementation.

---

## Phase 6 — Verify Initial Loss, Masking, and Overfit

Run these gates in order:

1. Initial loss is near `log(vocab_size)`.
2. Attention probability above the causal diagonal is exactly zero.
3. Changing a future token cannot change earlier-position logits.
4. One fixed tiny batch overfits to near-zero loss.
5. Greedy next-token accuracy on that memorized batch approaches 100%.
6. Saving and reloading produces identical logits in evaluation mode.
7. Fixed seed plus fixed decoding settings reproduces generation exactly.

Do not start a long run if any gate fails. A falling loss cannot compensate for
future-token leakage or target misalignment.

---

## Phase 7 — Pretrain Small Real Run

Train the tiny model on the repaired small corpus with causal language-model
loss. Track:

- training and validation loss;
- validation perplexity;
- tokens processed, not only optimizer steps;
- learning rate and gradient norm;
- tokens per second and wall time;
- peak GPU memory; and
- fixed-prompt samples from fixed seeds.

The paper manually tuned each model's learning rate on a 5% held-out WebText
sample. It reports a batch size of 512 and context length of 1,024, but does not
provide enough detail in the paper to reconstruct every optimizer and schedule
choice exactly. Record local choices as deviations rather than inventing
paper-exact values.

Save `best` and `final` checkpoints separately. Select `best` using validation
loss, never sample quality.

---

## Phase 8 — Shared Evaluation Harness

Build this once and reuse it for every later task:

- checkpoint and tokenizer loading;
- batched sequence log-probability;
- candidate continuation scoring;
- greedy and top-k generation;
- fixed prompt/seed protocol;
- task-specific metric functions;
- raw prediction export; and
- dataset overlap reporting.

Every evaluation report must include checkpoint hash, tokenizer hash, prompt
format, decoding settings, evaluated count, metric implementation, and excluded
examples.

---

## Phase 9 — removed

Dropped from scope by decision, 2026-09-21. The paper's §3.1 language-modeling
transfer (LAMBADA/CBT perplexity, WikiText-2, PTB, enwik8, text8, WikiText-103,
1BW) is not reproduced here.

Phase numbering is deliberately NOT renumbered: report filenames, checkpoint
names and cross-references elsewhere in this file are keyed to these numbers,
and shifting them would silently invalidate artifacts already on disk.

What is lost: the only evaluation on the task the model was actually trained
for, and the detokenizer work that goes with it. What is retained: held-out
validation perplexity on OpenWebText is already logged every eval interval by
Phase 7, so the in-distribution sanity check — does the Transformer beat the
Phase 4 bigram floor of 297.7 perplexity — survives without this phase.

---

## Phase 10 — Children's Book Test

CBT supplies 20 context sentences and a 21st sentence with one missing word.
Choose the correct word from ten candidates.

Follow the paper's language-model scoring rule: insert each candidate, score
that choice **and the remainder of the sentence**, then select the candidate
with the highest conditional probability.

Report common-noun and named-entity accuracy separately. The paper reports
93.30% and 89.05%, respectively, on validation because one test book, *The
Jungle Book*, overlapped WebText.

Required floor: random choice = 10% expected accuracy.

---

## Phase 11 — LAMBADA

LAMBADA asks the model to predict a passage's final word when broad context is
needed. Unlike CBT, it does not provide ten candidates.

Report two protocols separately:

1. unrestricted final-word prediction; and
2. any filtered protocol that forces a plausible sentence-final word.

The paper reports perplexity 8.63 and 63.24% accuracy with its stop-word filter;
raw accuracy was 52.66%. A semantically valid continuation is still wrong under
exact match if it is not the reference final word, so save qualitative error
categories as well as the score.

---

## Phase 12 — Winograd Schema Challenge

Score each possible resolution by its language-model probability. Implement and
report both full and partial scoring if following the paper.

The paper reports 70.70% accuracy, but the benchmark contains only 273 examples.
Always include a binomial confidence interval and the exact number correct;
small percentage changes can represent only a few examples.

---

## Phase 13 — CoQA Reading Comprehension

> **Not run.** Dataset downloaded and verified in `data/eval/`; no evaluator written.

Format the document, conversation history, and final `A:` cue exactly once and
freeze that protocol before evaluation. Use greedy decoding as the paper does.

The paper reports 55 F1 without training on CoQA's 127,000+ question-answer
pairs. Inspect errors for shallow retrieval heuristics, such as returning a
person's name from the passage whenever the question starts with “who.”

---

## Phase 14 — Summarization

> **Not run.** Dataset downloaded and verified in `data/eval/`; no evaluator written.

Append `TL;DR:` to each CNN/Daily Mail article, generate 100 tokens with top-k
sampling at `k=2`, and use the first three generated sentences as the paper's
summary protocol.

Compare against:

- three random article sentences;
- the article's first three sentences (`Lede-3`); and
- the reference summary using ROUGE-1, ROUGE-2, and ROUGE-L.

The paper's GPT-2 average ROUGE score is 21.40, only slightly above the 20.98
random-sentence baseline and far below Lede-3 at 31.55. A summary-shaped output
is not necessarily a faithful summary; record wrong entities, quantities,
causal relations, and article-recency bias.

---

## Phase 15 — Translation

> **Not run.** Dataset downloaded and verified in `data/eval/`; no evaluator written.

Prompt with example pairs in the form:

```text
english sentence = french sentence
```

Then append a new source sentence and use greedy decoding for the first
generated sentence. The paper reports 5 BLEU for English→French and 11.5 BLEU
for French→English.

This protocol contains demonstrations in the context. In modern terminology it
is in-context few-shot evaluation, even though no model parameters are updated.
Keep “no fine-tuning” separate from “no examples.”

---

## Phase 16 — Natural Questions

> **Not run.** Dataset downloaded and verified in `data/eval/`; no evaluator written.

Seed the context with question-answer examples to teach the expected short-answer
format, then measure exact match on held-out questions.

The paper reports 4.1% exact match overall and much higher accuracy among its
most confident predictions. Compare against a question-type majority-answer
baseline and report an accuracy-versus-coverage curve. Do not treat confidence
as correctness without calibration evidence.

---

## Phase 17 — Generalization vs. Memorization

> **Not run.** The 8-gram primitive exists (`src/evaluate.py:overlap_report`) but was never
> run against the benchmarks, so no contamination figure accompanies any score above.

Before interpreting any downstream score, measure train/evaluation overlap.
Follow the paper's basic analysis with normalized word 8-grams, then add exact
document hashes and near-duplicate checks where practical.

For each benchmark, report:

- percentage of evaluation 8-grams found in pretraining;
- count of highly overlapping examples;
- metric on all examples;
- metric after excluding overlapping examples; and
- examples of true duplicates versus common-phrase false alarms.

The paper found a small but consistent benefit from overlap. Large web corpora
make this a first-class evaluation requirement, not a cleanup footnote.

---

## Phase 18 — Scaling and Paper Comparison

Generated tables: `reports/phase_18_scaling.md` (`python -m src.scaling_report`).
Validation perplexity is on the same 90.9M-token held-out OpenWebText split for
every row. CBT is detokenized validation, 500 examples per subset.

### All runs

| Run | L | N | D | D/N | FLOPs | Val ppl | CBT-CN | CBT-NE | LAMBADA | +filter | LAMB ppl | WSC273 | GPU h |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Loop 1 | 4 | 102.9M | 0.01B | 0.10 | 6.2e15 | 389.53 | 25.6¹ | 16.2¹ | 0.0 | 0.0 | 27,166 | 48.4 | 0.1 |
| Loop 2 | 4 | 102.9M | 0.10B | 0.97 | 6.2e16 | 70.40 | 57.2² | 54.4² | 5.3 | 6.5 | 1,113 | 51.3 | 0.8 |
| Loop 3 | 6 | 128.1M | 0.10B | 0.78 | 7.7e16 | 63.58 | 59.8 | 53.8 | 5.6 | 7.0 | 996 | 52.0 | 0.9 |
| Loop 4 | 6 | 128.1M | 0.50B | 3.90 | 3.8e17 | 39.38 | 70.6 | 66.4 | 15.0 | 19.7 | 200 | 50.2 | 3.9 |
| loop4c | 6 | 128.1M | 0.80B | 6.21 | 6.1e17 | **32.48** | 75.4 | 68.6 | 18.8 | 25.6 | 84 | 49.1 | 5.8 |
| loop5 | 12 | 203.7M | 0.50B | 2.45 | 6.1e17 | 33.68 | 75.8 | 68.2 | 17.5 | 23.3 | 101 | 54.2 | 6.1 |
| loop4b | 6 | 128.1M | 2.00B | 15.61 | 1.5e18 | 28.64 | 76.4 | 73.0 | 22.2 | 28.3 | 57 | 54.6 | 14.3 |
| **sweepB** | 12 | 203.7M | 1.26B | 6.19 | 1.5e18 | **27.81** | **79.4** | 72.2 | 22.0 | **30.2** | **50** | 56.4 | 14.7 |
| llama_2L | 2 | 77.7M | 7.77B | 100 | 3.6e18 | 34.75 | 71.0 | 66.0 | 16.6 | 22.0 | 110 | 56.4 | 36.2 |
| *GPT-2 paper, 117M* | 12 | 117M | ~10B | ~85 | — | — | 87.65 | 83.4 | — | 45.99³ | 35.13 | — | — |
| *GPT-2 paper, 1542M* | 48 | 1.542B | ~10B | ~6.5 | — | — | 93.30 | 89.05 | 52.66 | 63.24 | 8.63 | 70.70 | — |

¹ Loop 1's downstream numbers come from `loop1_tiny`, the same config trained on
the 60k-document development slice (val ppl 396.74). The full-corpus Loop 1
checkpoint was never evaluated downstream.
² Loop 2's CBT JSON was overwritten by a report-name collision (since fixed).
The console output is the source for these two cells.
³ The paper's Table 3 LAMBADA accuracy column is the stop-word-filtered protocol
(1542M: 63.24, which §3.3 names as the filtered figure; 52.66 is unrestricted).
Paper token counts are approximate: WebText is ~40 GB ≈ 10B BPE tokens, and the
paper does not state tokens trained.

### Controlled comparisons

| Question | Pair | Held fixed | Result |
|---|---|---|---|
| Data, small D/N | Loop 1 → Loop 2 | model | 389.5 → 70.4, **5.5× better** |
| Depth | Loop 2 → Loop 3 | tokens | 70.4 → 63.6, 9.7% better, **D/N fell 0.97 → 0.78** |
| Data | Loop 3 → Loop 4 | model | 63.6 → 39.4, 38% better |
| **Compute allocation** | loop4c vs loop5 | **FLOPs** | 32.48 vs 33.68 — **D/N 6.21 beats 2.45** |
| **Compute allocation** | sweepB vs loop4b | **FLOPs** | 27.81 vs 28.64 — **D/N 6.19 beats 15.61** |

### What the results support

**Chinchilla's allocation principle holds, but the optimum is near D/N ≈ 6,
not 20.** At each of two compute budgets the winner has D/N ≈ 6.2, and the
two losers deviate in *opposite* directions — too many parameters at 6.1e17,
too many tokens at 1.5e18. That is an interior optimum, not a monotone trend.
It also sits almost exactly at GPT-2's own ratio (~6.5). Chinchilla's 20 came
from a different recipe; ours is fixed at one cosine schedule, one batch size
and one corpus, so this is the optimum *for this recipe*.

**Depth results early in the ladder were confounded, not negative.** Each
depth step at fixed tokens lowered D/N, so a weak gain measured the starvation
as much as the depth. `tokens_per_parameter` is now recorded for every run so
this is visible in the record rather than inferred.

**LLaMA-style over-training did not pay off at this scale.** The 2-layer
D/N=100 model used 2.35× the compute of sweepB and finished worst on
perplexity, CBT-CN/NE/V and LAMBADA. The caveat is essential: LLaMA's argument
is about *inference* cost for models of 7B+ parameters, and a 2-layer model is
very likely expressivity-limited in a way no amount of data fixes. This tests
one reading of that paper, not its claim.

**Downstream tasks track perplexity**, including the paper's qualitative
LAMBADA finding: the stop-word filter gains nothing at Loop 1, +1.2 points at
Loop 2, and +8.2 at sweepB. It only helps a model already producing plausible
words.

**Winograd never leaves chance.** 273 examples resolve nothing below 58.5%
accuracy; the best run reached 56.4%.

Every model is undertrained in the paper's sense: train and validation loss are
within 0.1 nats and validation loss was still falling at the end of every run.
The paper says the same of its own models ("still underfitting WebText").

---

## Project Structure

```text
reproduce_gpt2/
  papers/gpt2_unsupervised_multitask_learners.pdf
  data/ -> /media/vule/data/pinocchio/gpt2_data   (git-ignored, on the HDD)
    raw/openwebtext/          12.88 GB archive + 8.01M-document JSONL
    repaired/                 openwebtext_full.jsonl (7.99M documents)
    tokenized/owt_full/       train.bin 8.86B tokens, val.bin 90.9M, meta.json
    eval/                     CBT, LAMBADA, WSC, CoQA, CNN/DM, WMT-14, NQ-open
  src/
    download_data.py          OpenWebText from Zenodo, resumable, md5-verified
    extract_openwebtext.py    streams the nested .xz archive to JSONL
    inspect_data.py           Phase 1 checks + manual-reading dump
    repair_data.py            Phase 1.5, parallel, byte-identical to serial
    tokenizer.py              Phase 2, published GPT-2 BPE, offline
    dataset.py                Phase 3, packing, EOT, split, EpochSampler
    baselines.py              Phase 4, uniform/unigram/bigram at matched data
    model.py                  Phase 5, GPT-2 blocks, optional grad checkpointing
    verify_model.py           Phase 6 gates
    train.py                  Phase 7, records D/N per run
    evaluate.py               Phase 8 shared harness
    evaluate_cbt.py           Phase 10 (CN/NE/V/P, raw + detokenized)
    evaluate_lambada.py       Phase 11 (unrestricted / strict / stop-word filtered)
    evaluate_winograd.py      Phase 12 (full + partial scoring)
    download_eval_data.py     Phases 10-16 datasets
    scaling_report.py         Phase 18 table
    capacity_probe.py         compute-envelope measurements
  tests/                      37 tests
  runs/                       queue scripts, logs, .done markers (reboot-safe)
  reports/                    every phase report, JSON + Markdown
  checkpoints/                *_best.pt / *_final.pt
```

Large corpora, processed shards and checkpoints belong under
`/media/vule/data/pinocchio/gpt2_data`, not the system SSD. Queue state lives in
`runs/`, not `/tmp`: a reboot on 2026-09-24 cleared `/tmp` mid-queue, and only
the markers written to disk let the queue resume.

---

## Minimal Checklist Before First Real Pretraining Run

```text
[ ] Manually inspected 200+ lines/documents from the corpus   <- dump generated (reports/phase_01_manual_sample.txt), never read by hand
[x] Wrote data and repair reports
[x] Confirmed HDD data path is mounted and writable
[x] Verified byte-level tokenizer round trips
[x] Decoded and inspected a real next-token batch
[x] Verified exact one-token input/target shift
[x] Verified causal mask and no future-token influence
[x] Initial loss is near log(vocab_size)
[x] Model overfits one tiny batch
[x] Checkpoint save/load preserves logits
[x] Fixed seed reproduces generation
[x] Uniform, unigram, and bigram baselines recorded
```

## Minimal Checklist Before Downstream Evaluation

```text
[x] Best checkpoint selected only by held-out LM loss
[x] Prompt/scoring protocol frozen before evaluating labels
[x] Metric tested on hand-worked examples (unit tests; CBT/WSC walked through by hand)
[x] Raw predictions and decoding settings saved
[x] Random or simple task baseline recorded
[ ] Pretraining/evaluation overlap measured      <- Phase 17, not run
[ ] Results with contaminated examples removed reported separately   <- depends on Phase 17
[x] No-fine-tuning and zero-example claims named correctly
```

---

## Next Action

This reproduction is **closed**. The project moves on to InstructGPT.

Open items, in the order they would matter if work resumed here:

1. **Phase 17 contamination.** No score above carries an overlap figure. The
   primitive is `src/evaluate.py:overlap_report`; LAMBADA is the priority, since
   the paper reports 1.2% average overlap there.
2. **Phase 1 manual read.** `reports/phase_01_manual_sample.txt` (250 documents)
   was generated but never read by hand.
3. **Phases 13–16** (CoQA, CNN/DM, WMT-14, NQ-open). Datasets are downloaded and
   hash-verified under `data/eval/`; no evaluators exist.
4. **A second recipe for the D/N optimum.** The D/N ≈ 6 result is one schedule,
   one batch size and one corpus. Re-running the two iso-compute pairs with a
   different learning rate or batch would show whether the optimum moves.
5. **`checkpoints/sweepC_full_best.pt`** is a partial, stopped run with no
   report. Delete it or finish it.

Reproduce the best model:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -m src.train \
  --data data/tokenized/owt_full --run sweepB_full \
  --n-layer 12 --n-head 16 --n-embd 1024 --block-size 1024 \
  --batch-size 4 --grad-accum 8 --max-tokens 1260000000 --eval-every 1500
```
