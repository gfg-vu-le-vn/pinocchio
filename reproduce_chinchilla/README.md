# Chinchilla — Training Compute-Optimal Large Language Models

Fourth milestone (see repo root `README.md`). Leading word: **scaling law**.

The three earlier milestones each trained *a* model. This one asks how large the
model should have been. Given a fixed training budget `C`, the paper trains many
`(N parameters, D tokens)` pairs with `C = 6 N D`, finds the pair that minimises
loss at each budget, and shows the minimum moves so that `N` and `D` grow in
roughly equal proportion (`N_opt ~ C^0.5`, `D_opt ~ C^0.5`), not `N ~ C^0.73` as
Kaplan et al. concluded. Gopher (280B on 300B tokens) was therefore 4x too big
for its budget; Chinchilla (70B on 1.4T tokens) is the same compute spent
correctly.

Paper: `papers/chinchilla_training_compute_optimal.pdf` (arXiv 2203.15556).
Main ideas, in one page: **`paper_notes.md`** (`C = 6ND`, `D_opt ≈ 20N`, why Kaplan
differed).

> **Status (2026-09-23): done, inside `reproduce_gpt2`.** This folder holds
> the paper and the reading notes only. All the work for this milestone was
> carried out on the GPT-2 reproduction, because the question Chinchilla asks
> — is this model data-starved or capacity-starved? — is exactly the question
> the GPT-2 scaling loops had to answer about themselves. No separate code,
> tests or sweep live here.

---

## What was done, and where

Everything below is in `reproduce_gpt2/`.

| What | Where | What it gives |
|---|---|---|
| Chinchilla `D/N` ledger per training run | `src/train.py` (run JSON fields `tokens_per_parameter`, `chinchilla_optimal_tokens`, `chinchilla_ratio`) | Every run records how far it sits from `D_opt = 20 N` |
| Scaling table with the `D/N` column | `src/scaling_report.py` → `reports/phase_18_scaling.md` / `.json` | Loops 1–4 laid out as `(N, D, D/N, % of 20, val ppl, GPU h)` |
| Controlled comparisons read through `D/N` | `reports/phase_18_scaling.md` | Which resource binds at each rung, not just "bigger is better" |
| Token budgets for Loops 6–7 chosen against the ratio | `README.md` §0.5 "Global Scaling Loops" | 2B tokens each, equal for both tiers, so the depth comparison is fair |

The result that matters from `reports/phase_18_scaling.md`:

| Run | Layers | N | D | D/N | % of 20 | Val ppl |
|---|---:|---:|---:|---:|---:|---:|
| loop2_full | 4 | 102.9M | 100M | 0.97 | 4.9% | 70.40 |
| loop3_full | 6 | 128.1M | 100M | 0.78 | 3.9% | 63.58 |
| loop4_full | 6 | 128.1M | 500M | 3.90 | 19.5% | 39.38 |

- **Capacity at fixed data** (4L→6L at 100M tokens): 9.7% better, but `D/N`
  *fell* from 0.97 to 0.78. The larger model was given proportionally less data
  than the one it was compared against, so this step moved away from the
  compute-optimal line.
- **Data at fixed capacity** (6L, 100M→500M tokens): 38.1% better. Every run is
  far below `D/N = 20`, so the models are data-starved and adding tokens pays
  much more than adding layers. This is Chinchilla's claim observed on our own
  runs.

GPT-2 itself sits at `D/N ≈ 6.5` (1.542B parameters on ~10B tokens) and the paper
says every model "is still underfitting WebText". Being below 20 is therefore
faithful to the GPT-2 paper; recording the ratio is what tells you *why*.

## What was not done

The full IsoFLOP experiment — several `(N, D)` pairs at each of several fixed
budgets, a parabola per budget, a frontier through the minima, a parametric fit
of `L(N, D) = E + A/N^alpha + B/D^beta`, and a held-out prediction beating
"largest model" and "most data" — was **not run**. The root README lists it as
the milestone's reproduction target. Reasons:

- One RTX 2080 Ti. The GPT-2 loops 4–7 alone take about 3.5 days of the card.
- At our scale the ledger is dominated by things the paper can ignore. With
  GPT-2's 50,257-entry vocabulary, embeddings are 32% of `N` at `d = 768` and
  about 94% at `d = 128` (the paper's smallest model has 7%). The attention-score
  FLOPs that `6ND` omits are `seq_len / 6d` of the block matmuls: 0.67 at
  `d = 256, T = 1024` against 0.10 for the paper's models. A small-model sweep
  here would be measuring vocabulary cost, not the law.
- The GPT-2 loops already give the qualitative answer: the runs are on the
  data-starved side of the line, and data steps beat capacity steps.

If the sweep is ever run, the recipe is the GPT-2 one unchanged (context 1024,
16,384 tokens per step, peak LR 6e-4, AdamW (0.9, 0.95), wd 0.1, fp16) with one
rule added from Appendix B: the cosine cycle must end where the run ends, so
each point's schedule is set from its own `D`.

---

## The math the milestone rests on

**Compute ledger** `C = 6 N D`. Two FLOPs per parameter per token forward
(multiply, add), twice that backward: 6 per parameter per token. Attention
scores and softmax are outside this count; at the paper's shapes they are ~10%.

**Functional form** (eq. 2), read as a risk decomposition (Appendix D.2):

```text
L(N, D) = E + A / N^alpha + B / D^beta
          |     |            |
          |     |            estimation error: finite sample, finite steps
          |     approximation error: the best N-parameter function is not the ideal one
          entropy of the data under the ideal predictor
```

**Compute-optimal frontier** (eq. 4). Minimise `L` subject to `C = 6ND`.
Lagrange gives `alpha A N^-alpha = beta B D^-beta`, so

```text
N_opt(C) = G (C/6)^a     D_opt(C) = G^-1 (C/6)^b
G = (alpha A / (beta B))^(1/(alpha+beta))    a = beta/(alpha+beta)    b = alpha/(alpha+beta)
```

`a + b = 1` exactly, and `a = b` iff `alpha = beta`. "Scale parameters and data
equally" is the statement that approximation and estimation error decay at the
same rate. With the paper's `alpha = 0.34, beta = 0.28` this gives `a = 0.45`,
`b = 0.55`, and `D_opt / N_opt ≈ 20` across the range the paper measured. That
20 is the number carried into `reproduce_gpt2`.

**Fitting objective** (eq. 3 / eq. 11):

```text
min  sum_i Huber_delta( LSE(a - alpha log N_i, b - beta log D_i, e) - log L_i )
```

with `A, B, E = exp(a), exp(b), exp(e)` (positivity for free), `LSE` for
stability, `delta = 1e-3`, and L-BFGS from the Appendix D.2 grid of
initialisations.

**Why Kaplan got 0.73** (Appendix B): Kaplan's cosine cycles ran longer than
the training runs, so the small-data end of every curve was measured before the
learning rate had decayed. Under-decayed runs look worse, which makes more data
look less useful, which tilts the optimum toward `N`. A cycle 25% longer than
the run measurably worsens final loss.

---

## Layout

```text
papers/chinchilla_training_compute_optimal.pdf   the paper
paper_notes.md                                    one-page notes: 6ND, D_opt ≈ 20N, Kaplan, loss form
README.md                                         this file
```

Code, tests, run JSONs and the scaling report for this milestone:
`../reproduce_gpt2/src/train.py`, `../reproduce_gpt2/src/scaling_report.py`,
`../reproduce_gpt2/reports/phase_18_scaling.md`.
