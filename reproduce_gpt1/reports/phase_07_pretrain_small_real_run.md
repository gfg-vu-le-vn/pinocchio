# Phase 7 — Pretrain Small Real Run

Loop 1 (small model tier, tiny/small dataset tier): `GPTConfig(n_layer=4,
n_head=4, n_embd=256, block_size=128, dropout=0.1)`, 16,047,616 params.
Corpus: WikiText-2, repaired (Phase 1.5) and article-boundary-marked with
`<bos>` (Phase 3) -- 18,322 train chunks, 1,899 validation chunks at
block_size=128. Optimizer/schedule: the paper's own config as-is (Phase 7
README table) -- AdamW, max_lr=2.5e-4, warmup=2000 steps then cosine anneal
to 0, weight_decay=0.01 on non-bias/gain params only, batch_size=64,
epochs=100 (28,700 total steps). Run on GPU.

## Result

| Metric | Value |
|---|---|
| Initial (untrained) valid perplexity | 54,012.91 |
| **Best** valid perplexity | **202.92** (step 4,000 / epoch ~14) |
| **Final** valid perplexity (step 28,700) | **839.44** |
| Final train perplexity | ~11-13 |

Full validation trajectory (every 1,000 steps):

```
step  1,000: train_ppl=672.82   valid_ppl=672.10
step  2,000: train_ppl=240.32   valid_ppl=305.63
step  3,000: train_ppl=134.30   valid_ppl=225.62
step  4,000: train_ppl=85.68    valid_ppl=202.92   <- best point
step  5,000: train_ppl=61.00    valid_ppl=215.31   <- valid starts climbing
step 10,000: train_ppl=27.37    valid_ppl=357.17
step 15,000: train_ppl=15.63    valid_ppl=574.15
step 20,000: train_ppl=13.35    valid_ppl=741.61
step 25,000: train_ppl=11.56    valid_ppl=828.60
step 28,700: train_ppl~11-13    valid_ppl=839.44   <- worse than step 1,000
```

Checkpoint saved at the final step (`checkpoints/phase7_wikitext2_small.pt`)
-- this is deliberately the overfit end-of-schedule checkpoint, not the best
validation checkpoint (see "Decision" below).

## Deep Understanding: why this happened

The paper's 100-epoch schedule was tuned for **BooksCorpus, ~1 billion
words**. WikiText-2's train split is only ~2.36M tokens after repair --
roughly **400x smaller**. Running the literal paper epoch count on a corpus
that much smaller means every token gets ~400x the relative exposure the
paper intended, so severe overfitting by epoch 100 is the expected outcome
of this mismatch, not a pipeline bug. Train and validation perplexity
diverge almost immediately after step 4,000: train keeps improving all the
way to the end (the model is still learning to predict its own training
chunks better), while validation perplexity gets ~4x worse than its best
point and ends up *higher* than where it started at step 1,000 -- the model
is memorizing WikiText-2's 18,322 chunks across dozens of repeated passes
rather than learning generalizable language structure.

This connects directly to the paper's own framing: BooksCorpus was chosen
specifically because "it contains long stretches of contiguous text, which
allows the generative model to learn to condition on long-range
information" at a scale (~7,000 books) that can absorb 100 epochs without
this failure mode. WikiText-2 was never going to reproduce that regime --
Loop 1's actual job (per the README's Global Scaling Loops table) was to
prove the full pipeline runs correctly end-to-end at minimum scale before
any loop invests real compute, not to produce a well-generalizing language
model. That job is done: data -> tokenizer -> model -> optimizer/schedule ->
checkpointing -> perplexity tracking all executed correctly with zero bugs.
The overfitting curve above is itself evidence the loss/gradient/eval wiring
is correct -- a broken pipeline wouldn't produce a clean, monotonic
train-loss decrease alongside a coherent U-shaped validation curve.

## Decision

Keep the paper's literal epoch count and the final-step checkpoint as-is for
Loop 1, rather than adding early stopping or scaling epochs down to fit the
tiny corpus. Reasoning: Loop 2-4 move to progressively larger dataset tiers
(tiny -> small -> real, per the README's Dataset Tiers table) where this
epoch count will make far more sense relative to corpus size; solving
overfitting now with a Loop-1-specific epoch reduction would be solving a
problem that mostly disappears once the corpus tier actually scales up, at
the cost of Loop 1 no longer using the paper's real optimizer/schedule
config end-to-end. The finding (best valid_ppl=202.92 vs. final=839.44) is
documented here for anyone consuming this checkpoint downstream (e.g. Phase
9's zero-shot checks) to know they're working with an overfit-on-tiny-data
model, not a representative "real" GPT-1 pretraining result.

## Update: early stopping added, superseding the Decision above

`run_phase7_pretrain` was later given an `early_stop_patience` parameter
(default 3 evals with no new best valid_ppl), reversing the "keep the
literal epoch count" decision above -- grinding through the full 28,700-step
schedule after validation has clearly started overfitting wastes compute and
throws away the best checkpoint by ending on the worst one. Re-running Phase
7 with this code (same model/data/optimizer config, unchanged) now stops
much earlier:

| Metric | Value |
|---|---|
| Initial (untrained) valid perplexity | 54,012.91 |
| **Best** valid perplexity | **204.39** (step 4,000) |
| Stopped at | step 5,500 (3 evals with no improvement past step 4,000) |
| Final valid perplexity at stop | 224.96 |

```
step  500: train_ppl=1,776.30  valid_ppl=1,721.33
step 1,000: train_ppl=686.80   valid_ppl=670.60
step 1,500: train_ppl=354.78   valid_ppl=423.07
step 2,000: train_ppl=226.88   valid_ppl=305.35
step 2,500: train_ppl=173.92   valid_ppl=250.55
step 3,000: train_ppl=126.32   valid_ppl=223.93
step 3,500: train_ppl=93.53    valid_ppl=213.36
step 4,000: train_ppl=87.39    valid_ppl=204.39   <- best point
step 4,500: train_ppl=68.15    valid_ppl=208.19
step 5,000: train_ppl=62.42    valid_ppl=216.96
step 5,500: train_ppl=52.39    valid_ppl=224.96   <- early stop triggered here
```

Best valid_ppl (204.39) essentially matches the original run's best point
(202.92 at the same step) -- expected, since nothing about training up to
step 4,000 changed, only what happens after. The difference is stopping
~23,000 steps sooner instead of continuing to a 4x-worse final checkpoint.
Two checkpoints are now saved: `checkpoints/phase7_wikitext2_small_best.pt`
(step 4,000 weights, valid_ppl=204.39 -- use this one downstream, e.g. Phase
9's zero-shot checks) and `checkpoints/phase7_wikitext2_small_final.pt` (step
5,500 weights, the early-stop point). The original
`checkpoints/phase7_wikitext2_small.pt` (the pre-early-stopping, full
28,700-step run) is left in place for comparison but should not be used
downstream.
