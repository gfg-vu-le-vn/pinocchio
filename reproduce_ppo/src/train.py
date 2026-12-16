"""PPO + GAE on a discrete-action Gymnasium env. One run = one (config, seed).

Loop, per update (CleanRL `ppo.py` structure):
    1. Rollout: N envs x T steps with the current policy -> buffer of
       (obs, action, logprob, value, reward, done).        batch = N * T
    2. GAE once, over the whole rollout, with the ROLLOUT values.
    3. K epochs of minibatch SGD on the frozen batch, PPO-Clip loss.

Truncation vs termination (the bug `--truncation-as-terminal` reproduces):
    terminated -> the MDP really ended, V(s_{t+1}) = 0.
    truncated  -> a time limit cut the episode; the state still has value, so
                  the trainer adds gamma * V(final_obs) to r_t and then marks
                  done_t = 1. The GAE code never needs to know the difference.

Writes runs/<run_name>/metrics.csv (one row per update) and config.json.

Usage (from repo root):
    python -m reproduce_ppo.src.train --env-id CartPole-v1 --total-timesteps 500000
    python -m reproduce_ppo.src.train --env-id LunarLander-v3 --gae-lambda 0.0 --seed 2
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from .agent import Agent
from .core import compute_gae, ppo_loss

RUNS_DIR = Path(__file__).resolve().parent.parent / "runs"


@dataclass
class Config:
    env_id: str = "LunarLander-v3"
    total_timesteps: int = 1_000_000
    num_envs: int = 8
    num_steps: int = 256           # T per env per rollout -> batch 2048
    num_minibatches: int = 32
    update_epochs: int = 10        # K
    learning_rate: float = 2.5e-4
    anneal_lr: bool = True
    gamma: float = 0.999
    gae_lambda: float = 0.98
    clip_coef: float = 0.2         # <= 0 means no clipping (eps = inf)
    norm_adv: bool = True
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    truncation_as_terminal: bool = False  # ablation: drop the time-limit bootstrap
    seed: int = 1
    run_name: str = ""
    device: str = "cpu"            # small MLPs: CPU beats GPU transfer cost


def parse_args() -> Config:
    p = argparse.ArgumentParser()
    for name, default in asdict(Config()).items():
        flag = "--" + name.replace("_", "-")
        if isinstance(default, bool):
            p.add_argument(flag, type=lambda s: s.lower() in ("1", "true", "yes"), default=default)
        else:
            p.add_argument(flag, type=type(default), default=default)
    return Config(**vars(p.parse_args()))


def make_envs(cfg: Config) -> gym.vector.VectorEnv:
    envs = gym.vector.SyncVectorEnv(
        [lambda: gym.make(cfg.env_id) for _ in range(cfg.num_envs)],
        autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,  # final obs in info["final_obs"]
    )
    return gym.wrappers.vector.RecordEpisodeStatistics(envs)


def train(cfg: Config) -> Path:
    if not cfg.run_name:
        cfg.run_name = f"{cfg.env_id}__lam{cfg.gae_lambda}__clip{cfg.clip_coef}__s{cfg.seed}"
    out = RUNS_DIR / cfg.run_name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))

    random.seed(cfg.seed); np.random.seed(cfg.seed); torch.manual_seed(cfg.seed)
    torch.set_num_threads(1)  # many runs in parallel in sweep.py
    device = torch.device(cfg.device)

    envs = make_envs(cfg)
    obs_dim = envs.single_observation_space.shape[0]
    agent = Agent(obs_dim, envs.single_action_space.n).to(device)
    opt = torch.optim.Adam(agent.parameters(), lr=cfg.learning_rate, eps=1e-5)

    T, N = cfg.num_steps, cfg.num_envs
    batch_size = T * N
    minibatch_size = batch_size // cfg.num_minibatches
    num_updates = cfg.total_timesteps // batch_size
    clip = cfg.clip_coef if cfg.clip_coef > 0 else float("inf")

    obs_buf = torch.zeros((T, N, obs_dim), device=device)
    act_buf = torch.zeros((T, N), dtype=torch.long, device=device)
    logp_buf = torch.zeros((T, N), device=device)
    val_buf = torch.zeros((T, N), device=device)
    rew_buf = torch.zeros((T, N), device=device)
    done_buf = torch.zeros((T, N), device=device)

    next_obs = torch.as_tensor(envs.reset(seed=cfg.seed)[0], dtype=torch.float32, device=device)
    recent_returns: deque[float] = deque(maxlen=20)
    global_step, t0 = 0, time.time()

    f = (out / "metrics.csv").open("w", newline="")
    writer = None

    for update in range(1, num_updates + 1):
        if cfg.anneal_lr:
            opt.param_groups[0]["lr"] = cfg.learning_rate * (1 - (update - 1) / num_updates)

        # ---- 1. rollout -------------------------------------------------------
        for t in range(T):
            global_step += N
            obs_buf[t] = next_obs
            with torch.no_grad():
                action, logp, _, value = agent.get_action_and_value(next_obs)
            act_buf[t], logp_buf[t], val_buf[t] = action, logp, value

            o, r, term, trunc, info = envs.step(action.cpu().numpy())
            r = torch.as_tensor(r, dtype=torch.float32, device=device)

            # time-limit bootstrap: r_t += gamma * V(final_obs) where truncated (not terminated)
            boot = trunc & ~term
            if boot.any() and not cfg.truncation_as_terminal:
                final_obs = torch.as_tensor(np.stack(info["final_obs"][boot]), dtype=torch.float32, device=device)
                with torch.no_grad():
                    r[torch.as_tensor(boot, device=device)] += cfg.gamma * agent.get_value(final_obs)

            rew_buf[t] = r
            done_buf[t] = torch.as_tensor(term | trunc, dtype=torch.float32, device=device)
            next_obs = torch.as_tensor(o, dtype=torch.float32, device=device)

            if "episode" in info:
                recent_returns.extend(info["episode"]["r"][info["_episode"]].tolist())

        # ---- 2. GAE (once, rollout values) ------------------------------------
        with torch.no_grad():
            next_value = agent.get_value(next_obs)
            adv, ret = compute_gae(rew_buf, val_buf, done_buf, next_value, cfg.gamma, cfg.gae_lambda)

        b_obs = obs_buf.reshape(batch_size, obs_dim)
        b_act, b_logp = act_buf.reshape(-1), logp_buf.reshape(-1)
        b_adv, b_ret, b_val = adv.reshape(-1), ret.reshape(-1), val_buf.reshape(-1)

        # ---- 3. K epochs of minibatch PPO --------------------------------------
        stats: dict[str, list[float]] = {}
        for _ in range(cfg.update_epochs):
            perm = torch.randperm(batch_size, device=device)
            for start in range(0, batch_size, minibatch_size):
                mb = perm[start:start + minibatch_size]
                _, new_logp, entropy, new_val = agent.get_action_and_value(b_obs[mb], b_act[mb])
                mb_adv = b_adv[mb]
                if cfg.norm_adv:  # per-minibatch whitening, "37 details" item 7
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                out_d = ppo_loss(new_logp, b_logp[mb], mb_adv, new_val, b_ret[mb], entropy,
                                 clip, cfg.vf_coef, cfg.ent_coef)
                opt.zero_grad()
                out_d["loss"].backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(agent.parameters(), cfg.max_grad_norm)
                opt.step()
                for k, v in out_d.items():
                    stats.setdefault(k, []).append(float(v.detach()))
                stats.setdefault("grad_norm", []).append(float(grad_norm))

        # explained variance: 1 - Var[R - V] / Var[R]. ~1 = critic tracks returns, <=0 = useless
        var_ret = b_ret.var()
        explained_var = float(1 - (b_ret - b_val).var() / var_ret) if var_ret > 0 else float("nan")

        row = {
            "update": update,
            "global_step": global_step,
            "episodic_return": float(np.mean(recent_returns)) if recent_returns else float("nan"),
            "explained_variance": explained_var,
            "adv_raw_std": float(b_adv.std()),
            "lr": opt.param_groups[0]["lr"],
            "sps": int(global_step / (time.time() - t0)),
            **{k: float(np.mean(v)) for k, v in stats.items()},
        }
        if writer is None:
            writer = csv.DictWriter(f, fieldnames=list(row))
            writer.writeheader()
        writer.writerow(row)
        f.flush()
        if update % 10 == 0 or update == num_updates:
            print(f"[{cfg.run_name}] step {global_step:>8}  return {row['episodic_return']:8.1f}  "
                  f"kl {row['approx_kl']:.4f}  clipfrac {row['clipfrac']:.3f}  ev {explained_var:.2f}", flush=True)

    f.close()
    envs.close()
    return out


if __name__ == "__main__":
    train(parse_args())
