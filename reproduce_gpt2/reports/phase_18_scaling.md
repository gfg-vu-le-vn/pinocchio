# Phase 18 — Scaling, with Chinchilla D/N

Compute-optimal training sits near **D/N = 20** tokens per parameter
(Hoffmann et al. 2022). Below that the model is data-starved: its existing
parameters are undertrained, so adding more cannot help. GPT-2 itself is far
below the line — roughly 1.542B parameters on ~10B tokens, D/N ≈ 6.5 — and the
paper states every model "is still underfitting WebText". Being under 20 is
therefore faithful; the ratio is recorded to show *which* resource binds.

| Run | Layers | N params | D tokens | D/N | % of 20 | D for D/N=20 | Val ppl | GPU h |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| loop1_full | 4 | 102,898,688 | 9,994,240 | **0.10** | 0.5% | 2,057,973,760 | 389.53 | 0.10 |
| loop1_tiny | 4 | 102,898,688 | 9,994,240 | **0.10** | 0.5% | 2,057,973,760 | 396.74 | 0.08 |
| loop2_full | 4 | 102,898,688 | 99,991,552 | **0.97** | 4.9% | 2,057,973,760 | 70.40 | 0.83 |
| loop3_full | 6 | 128,091,136 | 99,991,552 | **0.78** | 3.9% | 2,561,822,720 | 63.58 | 0.85 |
| loop4_full | 6 | 128,091,136 | 499,990,528 | **3.90** | 19.5% | 2,561,822,720 | 39.38 | 3.89 |

## Controlled comparisons

- **capacity at fixed data** (4L→6L, 100M tokens): 70.40 → 63.58 = **9.7% better**; D/N 0.97 → 0.78
- **data at fixed capacity** (6L, 100M→500M tokens): 63.58 → 39.38 = **38.1% better**; D/N 0.78 → 3.90
- **data at fixed capacity** (4L, 10M→100M tokens): 389.53 → 70.40 = **81.9% better**; D/N 0.10 → 0.97

## Reading the ratio

A capacity step that *lowers* D/N is moving away from compute-optimal: the
larger model has proportionally less data than the smaller one it is being
compared against. When that happens, a weak capacity result says nothing about
capacity — it says the experiment was under-resourced.


