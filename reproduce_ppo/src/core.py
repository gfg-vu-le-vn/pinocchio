"""The two pieces of math this milestone exists for: GAE and the PPO loss.

Everything else in `src/` is plumbing (envs, rollout buffer, logging). These two
functions are left for you to write. `tests/test_core.py` defines what correct
means; run `python -m pytest reproduce_ppo/tests -q` from the repo root until it
is green, then `python -m reproduce_ppo.src.train` will learn.

Shapes: T = rollout steps, N = parallel envs. All tensors are float32 on the
same device.

Done convention used everywhere in this milestone:
    dones[t] = 1.0  <=>  the episode ENDED after action a_t was taken
                         (terminated, or truncated with the bootstrap already
                         folded into rewards[t] by the trainer).
    So s_{t+1} belongs to a new episode and V(s_{t+1}) must not leak into
    step t.
"""

from __future__ import annotations

import torch


def compute_gae(
    rewards: torch.Tensor,     # [T, N]  r_t
    values: torch.Tensor,      # [T, N]  V(s_t) from the rollout policy
    dones: torch.Tensor,       # [T, N]  1.0 if the episode ended at step t
    next_value: torch.Tensor,  # [N]     V(s_T), the state after the last step
    gamma: float,
    lam: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generalized Advantage Estimation (Schulman et al. 2015, eq. 16).

        delta_t = r_t + gamma * V(s_{t+1}) * (1 - done_t) - V(s_t)
        A_t     = sum_{l>=0} (gamma * lam)^l * delta_{t+l}     (stops at a done)
        R_t     = A_t + V(s_t)                                 (critic target)

    Compute it with ONE backward pass over t (O(T), not O(T^2)): find the
    recursion that expresses A_t through A_{t+1}.

    Sanity anchors (the tests check these):
        lam = 0  ->  A_t = delta_t                       (one-step TD error)
        lam = 1  ->  A_t = (discounted return to the end of the rollout,
                            bootstrapped with next_value) - V(s_t)

    Returns (advantages [T, N], returns [T, N]). No gradients needed.
    """
    raise NotImplementedError("Phase 1: write the backward GAE recursion")


def ppo_loss(
    new_logprob: torch.Tensor,  # [B] log pi_theta(a|s), carries grad
    old_logprob: torch.Tensor,  # [B] log pi_old(a|s), from the rollout
    advantages: torch.Tensor,   # [B] already normalised (or not) by the caller
    new_value: torch.Tensor,    # [B] V_theta(s), carries grad
    returns: torch.Tensor,      # [B] GAE critic target R_t
    entropy: torch.Tensor,      # [B] H[pi_theta(.|s)], carries grad
    clip_coef: float,           # epsilon; float('inf') disables clipping
    vf_coef: float,
    ent_coef: float,
) -> dict[str, torch.Tensor]:
    """PPO-Clip objective (Schulman et al. 2017, eq. 7 and 9), as a loss to MINIMISE.

        rho      = exp(new_logprob - old_logprob)
        pg_loss  = -mean( min(rho * A, clip(rho, 1 - eps, 1 + eps) * A) )
        v_loss   = 0.5 * mean( (V_theta(s) - R)^2 )
        loss     = pg_loss + vf_coef * v_loss - ent_coef * mean(entropy)

    Also return two diagnostics, computed without grad:
        approx_kl = mean( (rho - 1) - log rho )   # Schulman's k3 estimator, >= 0
        clipfrac  = mean( |rho - 1| > eps )       # fraction of samples clipped

    Returns a dict with keys:
        loss, pg_loss, v_loss, entropy, approx_kl, clipfrac
    `loss` must carry grad; the others are for logging.
    """
    raise NotImplementedError("Phase 1: write the clipped surrogate loss")
