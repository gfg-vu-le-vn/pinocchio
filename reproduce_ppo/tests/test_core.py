"""Phase 1 gates: what a correct GAE and PPO loss must satisfy.

The GAE reference here is the O(T^2) DEFINITION (sum of discounted TD errors,
cut at the first done), deliberately not the backward recursion you write in
`src/core.py`. Two different routes to the same number is the check.
"""
import math, sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from reproduce_ppo.src.core import compute_gae, ppo_loss


def gae_by_definition(rewards, values, dones, next_value, gamma, lam):
    T, N = rewards.shape
    v_next = torch.cat([values[1:], next_value[None]], 0)
    delta = rewards + gamma * v_next * (1 - dones) - values
    adv = torch.zeros_like(rewards)
    for n in range(N):
        for t in range(T):
            acc, w = 0.0, 1.0
            for k in range(t, T):
                acc += w * delta[k, n]
                if dones[k, n]:
                    break
                w *= gamma * lam
            adv[t, n] = acc
    return adv, adv + values


@pytest.fixture
def rollout():
    g = torch.Generator().manual_seed(0)
    T, N = 12, 3
    rewards = torch.randn(T, N, generator=g)
    values = torch.randn(T, N, generator=g)
    dones = (torch.rand(T, N, generator=g) < 0.2).float()
    next_value = torch.randn(N, generator=g)
    return rewards, values, dones, next_value


# ---- GAE ---------------------------------------------------------------------

@pytest.mark.parametrize("lam", [0.0, 0.5, 0.95, 1.0])
def test_gae_matches_definition(rollout, lam):
    adv, ret = compute_gae(*rollout, gamma=0.99, lam=lam)
    ref_adv, ref_ret = gae_by_definition(*rollout, gamma=0.99, lam=lam)
    assert adv.shape == ref_adv.shape
    torch.testing.assert_close(adv, ref_adv)
    torch.testing.assert_close(ret, ref_ret)


def test_lambda_zero_is_one_step_td_error(rollout):
    rewards, values, dones, next_value = rollout
    adv, _ = compute_gae(*rollout, gamma=0.9, lam=0.0)
    v_next = torch.cat([values[1:], next_value[None]], 0)
    torch.testing.assert_close(adv, rewards + 0.9 * v_next * (1 - dones) - values)


def test_lambda_one_is_monte_carlo_minus_baseline():
    # single env, no dones: A_0 = r0 + g r1 + g^2 r2 + g^3 V(s3) - V(s0). Values in between telescope away.
    r = torch.tensor([[1.0], [2.0], [3.0]])
    v = torch.tensor([[10.0], [-7.0], [4.0]])
    d = torch.zeros(3, 1)
    nv = torch.tensor([5.0])
    g = 0.5
    adv, ret = compute_gae(r, v, d, nv, gamma=g, lam=1.0)
    assert math.isclose(float(ret[0, 0]), 1 + g * 2 + g**2 * 3 + g**3 * 5, rel_tol=1e-6)
    assert math.isclose(float(adv[0, 0]), float(ret[0, 0]) - 10.0, rel_tol=1e-6)


def test_done_blocks_value_from_next_episode():
    # a huge V on the first state of the next episode must not leak backwards
    r = torch.tensor([[1.0], [0.0]])
    v = torch.tensor([[0.0], [1000.0]])
    d = torch.tensor([[1.0], [0.0]])
    adv, _ = compute_gae(r, v, d, torch.tensor([0.0]), gamma=0.99, lam=0.95)
    assert math.isclose(float(adv[0, 0]), 1.0, rel_tol=1e-6)


def test_envs_are_independent(rollout):
    rewards, values, dones, next_value = rollout
    adv, _ = compute_gae(*rollout, gamma=0.99, lam=0.95)
    rewards2 = rewards.clone(); rewards2[:, 1] += 100.0
    adv2, _ = compute_gae(rewards2, values, dones, next_value, gamma=0.99, lam=0.95)
    torch.testing.assert_close(adv[:, 0], adv2[:, 0])
    torch.testing.assert_close(adv[:, 2], adv2[:, 2])


# ---- PPO loss ----------------------------------------------------------------

def _loss(new_lp, old_lp, adv, clip=0.2, value=None, ret=None, ent=None, vf=0.5, ec=0.0):
    B = new_lp.shape[0]
    value = torch.zeros(B) if value is None else value
    ret = torch.zeros(B) if ret is None else ret
    ent = torch.zeros(B) if ent is None else ent
    return ppo_loss(new_lp, old_lp, adv, value, ret, ent, clip, vf, ec)


def test_returns_all_keys():
    out = _loss(torch.zeros(4), torch.zeros(4), torch.ones(4))
    assert set(out) >= {"loss", "pg_loss", "v_loss", "entropy", "approx_kl", "clipfrac"}


def test_on_policy_point_is_vanilla_policy_gradient():
    # rho = 1 everywhere: pg_loss = -mean(A), KL = 0, nothing clipped,
    # and d pg_loss / d logp_i = -A_i / B  (the REINFORCE gradient with a baseline)
    adv = torch.tensor([1.0, -2.0, 0.5, 3.0])
    lp = torch.log(torch.tensor([0.3, 0.1, 0.6, 0.2])).requires_grad_()
    out = _loss(lp, lp.detach().clone(), adv)
    assert math.isclose(float(out["pg_loss"]), -float(adv.mean()), rel_tol=1e-6)
    assert abs(float(out["approx_kl"])) < 1e-7
    assert float(out["clipfrac"]) == 0.0
    out["pg_loss"].backward()
    torch.testing.assert_close(lp.grad, -adv / 4)


@pytest.mark.parametrize("adv_sign, rho, expect_zero_grad", [
    (+1.0, 1.5, True),    # good action already pushed past 1+eps: stop pushing
    (+1.0, 0.5, False),   # good action made LESS likely: min() keeps the unclipped term, fix it
    (-1.0, 0.5, True),    # bad action already pushed below 1-eps: stop pushing
    (-1.0, 1.5, False),   # bad action made MORE likely: keep the gradient, undo it
])
def test_clip_is_pessimistic(adv_sign, rho, expect_zero_grad):
    old = torch.log(torch.tensor([0.2]))
    new = (old + math.log(rho)).clone().requires_grad_()
    out = _loss(new, old, torch.tensor([adv_sign]), clip=0.2)
    out["pg_loss"].backward()
    assert (abs(float(new.grad)) < 1e-8) == expect_zero_grad


def test_infinite_clip_is_unclipped_surrogate():
    old = torch.log(torch.tensor([0.2, 0.5]))
    new = old + torch.tensor([1.0, -1.0])
    adv = torch.tensor([2.0, 1.0])
    out = _loss(new, old, adv, clip=float("inf"))
    assert math.isclose(float(out["pg_loss"]), -float((torch.exp(new - old) * adv).mean()), rel_tol=1e-6)
    assert float(out["clipfrac"]) == 0.0


def test_clipfrac_and_kl_diagnostics():
    old = torch.zeros(4)
    new = torch.log(torch.tensor([1.0, 1.1, 1.3, 0.7]))  # rho = 1, 1.1, 1.3, 0.7
    out = _loss(new, old, torch.ones(4), clip=0.2)
    assert math.isclose(float(out["clipfrac"]), 0.5, rel_tol=1e-6)
    rho = torch.exp(new - old)
    assert math.isclose(float(out["approx_kl"]), float(((rho - 1) - (new - old)).mean()), rel_tol=1e-5)
    assert float(out["approx_kl"]) > 0


def test_total_loss_combines_terms():
    B = 3
    lp = torch.zeros(B)
    value = torch.tensor([1.0, 2.0, 3.0])
    ret = torch.tensor([0.0, 0.0, 0.0])
    ent = torch.tensor([0.5, 0.5, 0.5])
    adv = torch.tensor([1.0, 1.0, 1.0])
    out = _loss(lp, lp, adv, value=value, ret=ret, ent=ent, vf=0.5, ec=0.01)
    v_loss = 0.5 * float((value ** 2).mean())
    assert math.isclose(float(out["v_loss"]), v_loss, rel_tol=1e-6)
    assert math.isclose(float(out["loss"]), -1.0 + 0.5 * v_loss - 0.01 * 0.5, rel_tol=1e-6)
