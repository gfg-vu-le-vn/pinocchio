# Phase 6 — Model verification gates

Generated 2026-09-22T05:03:31+00:00 by `src/verify_model.py`.

Model: 102,898,688 parameters, n_layer=4 n_head=4 n_embd=1024 block_size=1024, tied embeddings=True.
Batch drawn from `data/tokenized/owt_repaired` with seed 1337.

**Overall: ALL GATES PASS**

| Gate | Result | Evidence |
|---|---|---|
| 1. initial loss near log(vocab_size) | PASS | expected=10.8249, got=11.0274, abs_error=0.2025 |
| 2. attention above the causal diagonal is exactly zero | PASS | max_prob_above_diagonal=0.0, max_row_sum_error=2.4e-07, layers_checked=4 |
| 3. a future token cannot change earlier-position logits | PASS | max_diff_before_change=0.0, max_diff_at_changed_position=2.515548 |
| 6. save/reload produces identical logits in eval mode | PASS | max_logit_diff=0.0 |
| 7. fixed seed + fixed decoding reproduces generation exactly | PASS | sampled_identical=True, greedy_identical=True |
| 4/5. one tiny batch overfits; greedy accuracy on it | PASS | loss_start=11.0274, loss_end=0.024654, greedy_accuracy=0.9907, steps=1600 |

## Note on gate 1

The expected initial loss is log(vocab_size) = 10.8249, but only when targets
are independent of inputs. Tied embeddings put wte[token] into the residual
stream, so logit_i = x . wte_i peaks at the input token: at initialization the
model ranks the current token ~155th of 50,257, a built-in copy prior. Scoring
targets == inputs reports ~9.67 and looks like a failure when nothing is wrong.
This suite scores real next-token targets.

