# PPO + GAE — Proximal Policy Optimization with Generalized Advantage Estimation

Bridge milestone between milestone 5 and milestone 6 (InstructGPT); see the repo
root `README.md`. Leading word: **trust region**.

InstructGPT's third stage is PPO with a per-token KL penalty. Learning that
loop on a 360M-parameter language model costs hours per experiment, and when it
breaks you cannot tell whether the bug is in the RL, the reward model or the
text. This milestone learns PPO and GAE where an experiment takes minutes and
every failure can be seen: classic-control envs with a 2x64 MLP. Then it moves
the same code to tokens.

Papers:
- PPO: Schulman et al. 2017, *Proximal Policy Optimization Algorithms*,
  arXiv 1707.06347 (eq. 7 clipped surrogate, eq. 9 combined loss).
- GAE: Schulman et al. 2015, *High-Dimensional Continuous Control Using
  Generalized Advantage Estimation*, arXiv 1506.02438 (eq. 16).

Guide: Huang et al. 2022, *The 37 Implementation Details of Proximal Policy
Optimization* (ICLR Blog Track,
https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/),
written around CleanRL's `ppo.py` (github.com/vwxyzjn/cleanrl). Same author as
the N+ RLHF paper that milestone 6 follows, and the same code style, so the
wiring carries over.

---

## 1. The math, in one page

**Policy gradient with a baseline.** `grad J = E[ grad log pi(a|s) * A(s,a) ]`.
Any baseline `b(s)` leaves the gradient unbiased; `A = Q - V` is the
lowest-variance choice in practice. Everything below is about estimating `A`
well (GAE) and taking a big step on it safely (PPO).

**GAE — the bias-variance dial.**

```
delta_t = r_t + gamma * V(s_{t+1}) * (1 - done_t) - V(s_t)        one-step TD error
A_t     = sum_l (gamma*lam)^l * delta_{t+l}                       exponentially weighted
        = delta_t + gamma*lam*(1 - done_t) * A_{t+1}              O(T) backward recursion
R_t     = A_t + V(s_t)                                            critic target
```

- `lam = 0`: `A_t = delta_t`. Trusts the critic completely. Low variance, but
  biased while `V` is wrong, which is always true early on.
- `lam = 1`: the `V(s_{t+k})` terms cancel in a telescoping sum, leaving
  `A_t = (discounted return) - V(s_t)`. Unbiased Monte Carlo, high variance.
- `gamma` sets *what* is optimised (horizon ~ `1/(1-gamma)`). `lam` only sets
  *how* it is estimated. Both shrink variance; only `gamma` changes the objective.

**PPO-Clip — a trust region without second derivatives.**

```
rho     = pi_theta(a|s) / pi_old(a|s)
L_clip  = E[ min( rho*A, clip(rho, 1-eps, 1+eps)*A ) ]
loss    = -L_clip + c_v * 0.5*(V_theta - R)^2 - c_e * H[pi_theta]
```

The `min` makes the objective a *pessimistic* bound: the gradient is cut off
only when moving `rho` further would *improve* the objective beyond the
`[1-eps, 1+eps]` band. A change that makes things worse is never clipped. That
is why `K = 10` epochs of SGD on one batch of data does not destroy the
policy. TRPO enforces `KL <= delta` with conjugate gradients; PPO gets most of
the same safety from one `min`.

**Two diagnostics that tell you what the trust region is doing.**

- `approx_kl = E[(rho - 1) - log rho]`: Schulman's k3 estimator, unbiased and
  always >= 0. Healthy: ~0.005–0.02 per update.
- `clipfrac = E[|rho - 1| > eps]`: how often the clip is active. Healthy:
  ~0.05–0.2. If it is near 0, `eps` does nothing; above ~0.3, the policy
  wants to move further than you let it.
- `explained_variance = 1 - Var[R - V] / Var[R]`: whether the critic can be
  trusted. This decides how low `lam` can safely go.

---

## 2. Layout

| Path | What | Who writes it |
|---|---|---|
| `src/core.py` | `compute_gae`, `ppo_loss`: **stubs** | **you** (Phase 1) |
| `tests/test_core.py` | 17 gates: GAE vs. its O(T²) definition, the `lam = 0/1` limits, done-masking, all four clip quadrants, KL/clipfrac | given |
| `src/agent.py` | separate actor/critic 2x64 tanh MLPs, orthogonal init | given |
| `src/train.py` | vector envs, rollout buffer, time-limit bootstrap, K-epoch minibatch loop, CSV logging | given; retype it in Phase 2 |
| `src/sweep.py` | one-knob grids × seeds, run in parallel on CPU | given |
| `src/plot_sweep.py` | return / explained variance / KL / clipfrac panels, mean ± seed band | given |
| `runs/` | `metrics.csv` + `config.json` per run (gitignored) | generated |
| `reports/` | sweep figures and the written findings | you |

Commands run from the repo root. The base env's `pytest_asyncio` plugin does not
work with the installed pytest, so pass `-p no:asyncio`:

```bash
python -m pytest -p no:asyncio reproduce_ppo/tests -q
python -m reproduce_ppo.src.train --env-id CartPole-v1 --total-timesteps 300000
python -m reproduce_ppo.src.sweep --experiment lambda          # 12 runs, LunarLander, ~parallel
python -m reproduce_ppo.src.plot_sweep --experiment lambda
```

Dependencies: `torch`, `gymnasium[box2d]` (1.3, installed), `pandas`, `matplotlib`.

---

## 3. Phases

**Phase 1 — Write the two cores.** Fill `compute_gae` and `ppo_loss` in
`src/core.py` until all tests are green. Before you code, work out on paper why
the backward recursion needs `(1 - done_t)` in *both* places: in `delta_t`, and
in front of `A_{t+1}`.
Gate: 17/17 tests pass.

**Phase 2 — CartPole smoke test, then retype the trainer.** Run CartPole for
300k steps. Then rewrite `train.py` from memory using the "37 details" post, and
check that your version still gets the same curve.
Gate: return reaches 500 (the cap) within ~150k steps on 3 seeds.
Reference: see §5.

**Phase 3 — LunarLander baseline.** Defaults: 8 envs × 256 steps, batch 2048,
32 minibatches, 10 epochs, lr 2.5e-4 annealed, `gamma` 0.999, `lam` 0.98,
`eps` 0.2, entropy 0.01. (CleanRL's classic-control `gamma` 0.99 / `lam` 0.95
plateaus at ~170 here; see §5 and the `gamma` experiment.)
Gate: 3-seed mean return > 200 (Gymnasium's "solved" threshold) by 1M steps.

**Phase 4 — Ablations.** One knob at a time, 3 seeds each, the baseline value
included in every grid (`src/sweep.py`):

| Experiment | Grid (baseline **bold**) | Prediction to write down *before* running |
|---|---|---|
| `lambda` | 0, 0.9, **0.98**, 1.0 | `lam=0` learns slowly early on (biased by a bad critic); `lam=1` has the widest seed band. Explained variance shows when small `lam` becomes safe |
| `gamma` | 0.99, **0.999** | The horizon is ~`1/(1-gamma)`: ~100 steps at 0.99, but a landing takes a few hundred steps, so the +100 touchdown bonus is discounted to almost nothing while the fuel cost is immediate. Expect a hover plateau at 0.99. Confirm it by recording episodes (`gym.wrappers.RecordVideo`), not only from the curve. This is the one knob that changes *what* is optimised, not *how well* it is estimated |
| `clip` | 0.05, **0.2**, 0.5, ∞ | ∞ with 10 epochs: KL explodes, return collapses. 0.05: stable but slow, clipfrac high |
| `epochs` | 1, 4, **10**, 30 | More reuse means more off-policy data: KL and clipfrac grow with K; 30 is where the clip has to do the work |
| `norm_adv` | **on**, off | Off: the gradient scale follows the reward scale (`adv_raw_std` column); LunarLander's ±100 crash reward makes it worse |
| `truncation` | **bootstrap**, treat-as-terminal | Clearest on CartPole (500-step cap): the critic is taught that being alive at step 500 is worth 0, a fact about the clock that is not in the observation, so the policy holds the cap less reliably. Read the return panel, not EV: once every episode hits the cap, `Var[R] → 0` and explained variance is noise for both settings |

Gate: a figure per experiment in `reports/` and one paragraph per figure that
says whether the prediction held and *why*, citing the diagnostic panel that
shows it.

**Phase 5 — Pixels (optional).** Atari Breakout from CleanRL's
`ppo_atari_envpool.py`: the actor and critic share a CNN trunk, there are 8 envs
and frame stacking. Or MuJoCo HalfCheetah (`ppo_continuous_action.py`): a
Gaussian policy, so `log pi` is a sum over action dimensions and the entropy
bonus behaves differently.

**Phase 6 — Toy RLHF: PPO on tokens.** Use the `reproduce_gpt2` (or GPT-1)
checkpoint as the policy and a frozen copy as the reference:

- state = prompt + tokens so far, action = next token, episode = one completion
- reward at the last token only = a scripted score (e.g. fraction of words
  containing "e"), plus a per-token `-beta * (log pi - log pi_ref)` at every
  token
- value head = a linear layer on the final hidden state; GAE runs over the
  *token* axis, with `gamma = 1` and `lam = 0.95` as in N+

Gate: proxy reward rises, KL to the reference rises, and a `beta` sweep shows
reward hacking at small `beta` (degenerate "eee eee" text). Write up that
failure mode before you start milestone 6.

---

## 4. Success evidence (milestone checklist)

- [ ] 17/17 core tests green
- [ ] CartPole 500 in ≤150k steps, 3 seeds
- [ ] LunarLander > 200 at 1M steps, 3 seeds
- [ ] Six ablation figures + written predictions vs. outcomes
- [ ] Toy-RLHF run with a `beta` sweep and one reward-hacking episode captured
- [ ] Discrepancies vs. the 37-details post noted (value-loss clipping is
      omitted here on purpose: Andrychowicz et al. 2021 found it does not help
      and can hurt)

---

## 5. Scaffold verification (2026-10-02)

Before the stubs were handed over, the pipeline was checked end to end with a
reference `core.py` kept outside the repo: 17/17 tests passed, and a GAE
missing the `(1 - done_t)` in its recursion failed them (a mutation check that
the gates catch the classic bug). Training results with the reference cores:

| Run (reference cores, 1M steps unless noted) | Result |
|---|---|
| CartPole, `gamma` 0.99 / `lam` 0.95, 1 seed, 300k | ≥ 475 at 37k steps, holds 499 |
| CartPole, defaults (`gamma` 0.999 / `lam` 0.98), 3 seeds, 200k | ≥ 475 at 55k / 74k / 66k steps; final 499 / 452 / 499 |
| LunarLander, `gamma` 0.99 / `lam` 0.95, 3 seeds | final 168 ± 32; first ≥ 200 at 358k, 655k, never |
| LunarLander, defaults (`gamma` 0.999 / `lam` 0.98), 3 seeds | **final 257 ± 9**; first ≥ 200 at 209k–317k |
| CartPole truncation sweep, 2 seeds, 150k | bootstrap 499 ± 0; treat-as-terminal 488 ± 7 |

"Final" = mean training return over the last 10% of updates: the stochastic
policy, last 20 episodes, entropy bonus still on. A greedy evaluation would
score higher. Runtime: ~2.5k env steps/s per CPU process, so 1M steps ≈ 7 min,
and a 12-run sweep finishes in about that time on 24 cores.

Two lessons came out of the check itself:
- **Explained variance is undefined at the cap.** Once every CartPole episode
  reaches 500, `Var[R] → 0`, and EV swings between −3 and +0.5 even though the
  critic is fine. Read EV only while returns still vary.
- **`gamma` changes the task.** The `gamma` 0.99 baseline, standard for
  CartPole, never reliably solves LunarLander in 1M steps. That is why the
  defaults use 0.999.
