"""Run a grid of (setting x seed) PPO runs in parallel, one CPU process each.

Each experiment varies ONE knob from the baseline Config and keeps the rest
fixed, so any difference in the curves is caused by that knob.

Usage (from repo root):
    python -m reproduce_ppo.src.sweep --experiment lambda
    python -m reproduce_ppo.src.sweep --experiment clip --env-id CartPole-v1 --total-timesteps 300000
    python -m reproduce_ppo.src.plot_sweep --experiment lambda
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

from .train import Config, train

# experiment name -> (Config field, values). Baseline value marked in README.
EXPERIMENTS: dict[str, tuple[str, list]] = {
    "lambda": ("gae_lambda", [0.0, 0.9, 0.98, 1.0]),          # bias-variance dial
    "gamma": ("gamma", [0.99, 0.999]),                        # horizon = objective
    "clip": ("clip_coef", [0.05, 0.2, 0.5, 0.0]),             # 0.0 = no clipping
    "epochs": ("update_epochs", [1, 4, 10, 30]),              # sample reuse
    "norm_adv": ("norm_adv", [True, False]),
    "truncation": ("truncation_as_terminal", [False, True]),  # the bootstrap bug
}


def run_name(exp: str, env_id: str, field: str, value, seed: int) -> str:
    return f"{exp}/{env_id}__{field}={value}__s{seed}"


def _run(cfg: Config) -> str:
    return str(train(cfg))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--experiment", choices=list(EXPERIMENTS), required=True)
    p.add_argument("--env-id", default="LunarLander-v3")
    p.add_argument("--total-timesteps", type=int, default=1_000_000)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = p.parse_args()

    field, values = EXPERIMENTS[a.experiment]
    base = Config(env_id=a.env_id, total_timesteps=a.total_timesteps)
    cfgs = [
        replace(base, **{field: v}, seed=s, run_name=run_name(a.experiment, a.env_id, field, v, s))
        for v in values for s in range(1, a.seeds + 1)
    ]
    print(f"{len(cfgs)} runs on {a.workers} workers: {field} in {values}, {a.seeds} seeds")
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for path in ex.map(_run, cfgs):
            print("done", path)


if __name__ == "__main__":
    main()
