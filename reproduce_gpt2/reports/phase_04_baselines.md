# Phase 4 — Dumb baselines

Generated 2026-09-22T09:14:35+00:00 by `src/baselines.py`.

Corpus `data/tokenized/owt_full` — 8,856,415,506 train tokens, 90,855,810 validation tokens,
vocabulary 50,257, same uint16 streams the model trains on.

| Baseline | Fitted on | Cross-entropy (nats) | Perplexity |
|---|---:|---:|---:|
| uniform | — | 10.8249 | 50,257.0 |
| unigram@10M | 10M | 7.5688 | 1,936.8 |
| bigram@10M | 10M | 6.1592 | 473.0 |
| unigram@100M | 100M | 7.5597 | 1,919.3 |
| bigram@100M | 100M | 5.7052 | 300.4 |

## Matched data, or the comparison is invalid

A baseline fitted on the full training split is **not** a comparator for a model
trained on a fraction of it. Loop 1 saw 10M tokens; the bigram fitted on the full
66M split reaches 297.7 perplexity and appears to beat the Transformer's 396.7,
while the bigram fitted on the same 10M reaches 432.3 and loses to it. Same model,
same validation set, opposite conclusion -- the only thing that changed was how much
data the *baseline* was given. Always quote the row whose `Fitted on` matches the
model's training tokens.

## What each number licenses you to claim

- Beating **uniform** (50,257 ppl) means the model learned *something*.
- Beating **unigram** (1,937 ppl) means it learned which tokens are common.
- Beating **bigram** (473 ppl) is the first evidence it uses context beyond the immediately preceding token. A Transformer that lands near bigram has a bug, not a result.

## Details

- unigram: 48,954 of 50,257 vocabulary entries appear in training (97.4% coverage), add-α = 1.0
- bigram: 2,248,759 distinct bigrams in training; 81.2% of validation bigrams were seen in training; interpolation λ = 0.9

