# Loop 4.5 Closure Report

Leading word: **corpus scaling**. Loop 4.5 holds Loop 4's large transformer
(8 layers, 8 heads, width 512, context 128), tokenizer, optimizer, and
full-GLUE protocol fixed while replacing the 20M-token WikiText-103 stream
with the repaired BookCorpus-like stream.

## Corpus and gate

- The local source contains 74,004,228 nonblank sentence records. Repair kept
  48,219,033 and removed 25,785,195, principally 25,778,333 exact normalized
  duplicate lines. Full provenance and repair counts are in
  `../loop_4_5_data.md`.
- The packed cache contains 724,611,360 GPT-2 BPE tokens. Exactly 724,366,347
  tokens form 5,615,243 training windows; a disjoint 244,971-token tail forms
  1,899 in-domain validation windows. The final 42 tokens cannot form a full
  129-token shifted window.
- No exact normalized match was found among the 2,180 sufficiently long
  WikiText validation keys checked. The source lacks book identifiers, so
  neither book-level deduplication nor a book-boundary split is possible.
- The 50,973,696-parameter model/loss gate passed: initial loss was 10.8957
  versus `log(vocab_size)=10.8250`, and a fixed batch overfit to 0.000335.

## Pretraining protocol

The official run performs exactly 87,739 optimizer steps: one shuffled pass
over every training window. The learning rate warms up for 2,000 updates and
then cosine-decays to zero. In-domain perplexity is evaluated every 500 steps
to select a checkpoint, but early stopping is disabled so “full corpus” means
every retained training token is exposed once.

Two aborted pilots are retained in `PILOT.md`. The first demonstrated that
WikiText perplexity is a poor early-stopping signal under severe domain shift.
The second used the correct in-domain selector but exposed only 5.2% of the
corpus before we caught that the inherited early-stop rule could contradict
the full-corpus claim. Neither pilot contributes a downstream result.

Both saved checkpoints were loaded into fresh model instances and evaluated
independently on the complete in-domain and external validation streams:

| Checkpoint | Step | BookCorpus validation perplexity | External WikiText perplexity |
|---|---:|---:|---:|
| selected best | 82,500 | 10.3965 | 4,424.7275 |
| final | 87,739 | 10.4008 | 4,418.0386 |

The selected checkpoint is the in-domain minimum, as specified before the
run. Its advantage over the final checkpoint is small (0.0043 perplexity),
and it occurs after about 94% of the one-pass schedule. The external result
is deliberately diagnostic: the final checkpoint is slightly better there,
but external WikiText never participates in selection.

## Matched downstream comparison

Loop 4's eight seed-0 large scratch jobs are reused as the exact control:
scratch initialization has no pretraining-corpus input, and the architecture,
GLUE data, trainer, and seed are unchanged. Loop 4.5 runs eight new jobs from
the selected BookCorpus checkpoint. This reuse avoids turning an identical
condition into an unnecessary stochastic rerun. All metrics use the strict
leakage-free validation splits after exactly three fine-tuning epochs.

| Task | Metric | Scratch | Pretrained | Delta |
|---|---|---:|---:|---:|
| CoLA | MCC | 0.0439 | 0.1360 | +0.0920 |
| SST-2 | accuracy | 0.8005 | 0.8922 | +0.0917 |
| RTE | accuracy | 0.4740 | 0.5665 | +0.0925 |
| QNLI | accuracy | 0.6362 | 0.7972 | +0.1610 |
| MNLI | accuracy | 0.6280 | 0.7478 | +0.1198 |
| MRPC | F1 | 0.6364 | 0.8145 | +0.1782 |
| QQP | F1 | 0.6476 | 0.7257 | +0.0782 |
| STS-B | Pearson | 0.0688 | 0.6594 | +0.5905 |

All 16 manifest entries have exit code 0, seed 0, and exactly three epochs.
QQP uses two 16-example microbatches per effective batch of 32 for both the
reused scratch control and the new pretrained job. This preserves its 34,074
optimizer steps and example/token-weighted objective; only dropout-mask
layout differs from a physical batch of 32.

## Behavioral interpretation

Pretraining improves all eight downstream metrics in this seed. The largest
change is STS-B Pearson (+0.5905), followed by MRPC F1 (+0.1782) and QNLI
accuracy (+0.1610). The gains span acceptability, sentiment, entailment,
paraphrase, and similarity tasks, so they are not explained by a single
classifier head or label geometry.

The perplexity contrast exposes an important mental model. Perplexity is the
exponential of mean token negative log-likelihood, so a modest-looking loss
shift becomes a large ratio after exponentiation. Here the selected model's
mean loss is about 2.341 nats/token in-domain but 8.395 on WikiText: a 6.053
nat gap and a 426-fold perplexity ratio. The same tokenizer is used, so this
is evidence of predictive distribution shift—genre, formatting, vocabulary,
and local continuation statistics—not an incompatible vocabulary. Broad
GLUE gains despite that external language-model mismatch show that useful
features in the residual stream can transfer even when next-token
calibration does not.

Against Loop 4's WikiText-pretrained large checkpoint, Loop 4.5 is higher on
six tasks, tied on RTE, and lower on QNLI by 0.0042. The largest cross-loop
change is STS-B (+0.4770). This comparison is descriptive, not a clean
domain-only effect: Loop 4.5 exposes 724.4M training tokens versus Loop 4's
20M, a 36.2-fold increase, and uses a one-pass schedule rather than the old
early-stop trajectory. In-domain perplexities across the two corpora are not
commensurate.

The stopped in-domain pilot reached 15.85 perplexity after only 5.2% of the
windows; the official selected checkpoint reaches 10.3965 near the end of
the complete pass. This does not isolate a causal learning curve because the
pilots are separate runs, but it demonstrates why eligibility to sample the
whole corpus was not an adequate substitute for actual exposure.

## Limitations and decision

This is a corpus-scale experiment, not a clean domain-only intervention:
Loop 4.5 exposes substantially more unique tokens than Loop 4. Perplexities
across BookCorpus and WikiText are distribution-dependent and must not be
compared as if they used the same test distribution. Downstream deltas use one
seed and therefore are observations, not confidence intervals.

The historical BookCorpus payload also has documented copyright, duplicate-
book, genre-skew, and content concerns. The local educational reproduction
does not redistribute source or repaired text. Sentence-level deduplication
cannot repair biases or identify duplicate books after boundary metadata has
been lost.

**Decision — pass and close.** The full-corpus invariant is satisfied, both
checkpoints pass independent reload evaluation, all 16 matched downstream
conditions complete, and pretraining improves every GLUE task in the fixed
seed. Loop 4.5 therefore establishes the paper-like corpus-scale result and
closes. Loop 5 should reuse this exact repaired corpus and full-GLUE protocol
while moving to the paper-like 12-layer, 12-head, width-768 model with
context 512; that transition intentionally changes both capacity and context
length and must be interpreted accordingly.
