# Chinchilla — main ideas

Paper: Hoffmann et al. 2022, *Training Compute-Optimal Large Language Models*
(`papers/chinchilla_training_compute_optimal.pdf`). Read for the two rules the
rest of the roadmap will use: **`C = 6 N D`** and **`D_opt ≈ 20 N`**.

---

## 1. Compute ledger: `C = 6 N D`

`C` training FLOPs, `N` parameters, `D` training tokens.

Where the 6 comes from. Every weight that multiplies an activation costs one
multiply and one add per token in the forward pass: **2 FLOPs per parameter per
token**. Backward costs twice the forward, because two gradients are formed at
each layer, one with respect to the activations (to keep propagating) and one
with respect to the weights (to update): **4 FLOPs**. Forward plus backward:

```text
2 (forward) + 4 (backward) = 6 FLOPs per parameter per token   →   C = 6 N D
```

What it leaves out. Attention scores `Q Kᵀ` and `softmax·V` cost `4·T·d` per
token per layer but involve no parameter, so `6ND` ignores them. Their share of a
block's matmul FLOPs is `T / (6 d)`: at Chinchilla's `T = 2048, d ≥ 640` that is
under 10%, so the paper's exact count (Appendix F) is within 0.99–1.10 of `6ND`
(Table A4). At GPT-2-small scale, `d = 256, T = 1024`, the share is 67%. The
approximation is the paper's, not a law of nature.

Which `N`. The paper counts embedding parameters in `N`. Kaplan et al. did not.
With a tied 50k-vocabulary head the embedding also *is* the output matmul, so
including it is the honest count of work done per token.

---

## 2. The experiment: fix `C`, trade `N` against `D`

Question: for a fixed budget, is loss lower with a bigger model on fewer tokens
or a smaller model on more tokens? Over 400 models, 70M to 16B parameters, 5B to
500B tokens, one epoch each. Three independent readings of the same data:

| Approach | Leading word | Method | `N_opt ∝ C^a` | `D_opt ∝ C^b` |
|---|---|---:|---:|---:|
| 1 | training-curve envelope | fix `N`, train with 4 token horizons, take the lowest loss at each FLOP count | 0.50 | 0.50 |
| 2 | IsoFLOP slice | fix `C`, vary `N` (so `D = C/6N`), fit a parabola in `log N`, read the minimum | 0.49 | 0.51 |
| 3 | risk decomposition | fit `L(N,D) = E + A/N^α + B/D^β` to all runs, minimise under `6ND = C` | 0.46 | 0.54 |
| Kaplan 2020 | | | 0.73 | 0.27 |

All three say the same thing: **parameters and tokens should grow together, each
as the square root of compute.** Kaplan's 0.73 said "spend almost everything on
model size", and GPT-3 (175B on 300B tokens), Gopher (280B on 300B), MT-NLG
(530B on 270B) followed it.

---

## 3. The rule of thumb: `D_opt ≈ 20 N`

If `a = b = 0.5`, then `N_opt = k_N √C` and `D_opt = k_D √C`, so `D_opt / N_opt`
is a **constant**. Table 3 (Approach 1) gives that constant:

| `N` | `D_opt` | `D/N` | `C = 6ND` |
|---:|---:|---:|---:|
| 400M | 8.0B | 20.0 | 1.9e19 |
| 1B | 20.2B | 20.2 | 1.2e20 |
| 10B | 205B | 20.5 | 1.2e22 |
| 67B | 1.5T | 22 | 5.8e23 |
| 175B | 3.7T | 21 | 3.9e24 |
| 280B | 5.9T | 21 | 9.9e24 |

So **≈ 20 tokens per parameter**. Substituting into the ledger:

```text
D = 20 N   →   C = 6 · N · 20 N = 120 N²   →   N_opt = √(C / 120),   D_opt = 20 √(C / 120)
```

Check on the paper's own headline: Gopher's budget `C = 5.76e23` gives
`N_opt = √(5.76e23 / 120) ≈ 69B` and `D_opt ≈ 1.4T`. That is Chinchilla: 70B
parameters, 1.4T tokens, same compute as Gopher, and it beats Gopher on almost
every benchmark (MMLU 67.5% vs 60.0%) while being 4x cheaper to run at inference.
Gopher itself, by the same rule, was **17x under-trained**: a 280B model wants
5.9T tokens and 9.9e24 FLOPs.

Where 20 stops being exact. Approach 3 has `α = 0.34 ≠ β = 0.28`, so its ratio
drifts upward with compute: `D/N ≈ 23` at 400M, 41 at 10B, 61 at 67B (Table
A3). "20" is the Approach 1/2 number; the honest statement is *roughly 20, and
if anything more at larger budgets*. Later work (LLaMA) deliberately trains far
past 20x because inference cost, not training cost, dominates a deployed model.

---

## 4. Why Kaplan got 0.73: cosine calibration

Kaplan et al. trained every model size with the *same* token count and the same
learning-rate schedule. A model whose cosine cycle is longer than its run never
gets its learning rate decayed, and ends at a loss that is worse than it could
have reached. That penalty falls on the small-`N`, large-`D` side of every
comparison, which tilts the frontier toward big models. Chinchilla sets the
cosine cycle length equal to the number of training tokens for every run
(Appendix B: overshooting the cycle by more than 25% measurably hurts). Second,
most of Kaplan's runs were under 100M parameters; Chinchilla's are mostly over
500M.

---

## 5. The loss form and what its terms mean

```text
L(N, D) = E + A/N^α + B/D^β        E = 1.69,  A = 406.4,  B = 410.7,  α = 0.34,  β = 0.28
```

- `E`: the entropy of the text under the ideal predictor. No model, however
  large or long-trained, gets below it.
- `A/N^α`: approximation error. The best function `N` parameters can express is
  still short of the ideal one.
- `B/D^β`: estimation error. A finite sample and finite optimizer steps leave the
  model short of the best function in its class.

Minimising under `6ND = C` gives the closed form

```text
N_opt = G (C/6)^a,   D_opt = G⁻¹ (C/6)^b,   a = β/(α+β),  b = α/(α+β),  G = (αA / βB)^(1/(α+β))
```

so `a + b = 1` exactly, and `a = b` iff `α = β`. "Scale `N` and `D` equally" is the
statement that approximation error and estimation error decay at the same rate.
The fit is done on `log L` with a Huber loss (`δ = 1e-3`) so a few badly-behaved
small runs cannot drag it, and L-BFGS from a grid of 4,500 starts.

---

## 6. Consequences

1. **Data, not parameters, is the bottleneck.** Compute-optimal 500B and 1T
   models need 11T and 21T tokens. The paper flags that high-quality text at
   that scale may not exist, and that every run here was single-epoch; the
   multi-epoch regime is an open question it leaves.
2. **Smaller is cheaper twice.** A compute-optimal model is 4x smaller than the
   Kaplan-style one for the same budget, so fine-tuning, serving and memory all
   drop with it.
3. **Schedules are part of the experiment.** A scaling result is only as good as
   the per-run tuning underneath it; an uncalibrated learning-rate cycle produced
   a wrong exponent that steered two years of large models.
