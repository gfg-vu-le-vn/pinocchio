"""Plot one sweep: mean across seeds (line) and min..max across seeds (band).

Four panels, because the return curve alone cannot tell you WHY a setting won:
    episodic_return     -- the outcome
    explained_variance  -- is the critic good enough to trust small lambda?
    approx_kl           -- how far each update moved the policy
    clipfrac            -- how often the trust region was binding

Usage (from repo root):
    python -m reproduce_ppo.src.plot_sweep --experiment lambda
    -> reproduce_ppo/reports/sweep_lambda_<env>.png
"""

from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .train import RUNS_DIR

REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"
PANELS = ["episodic_return", "explained_variance", "approx_kl", "clipfrac"]


Run = dict[str, np.ndarray]  # column name -> values, one per update


def read_metrics(path: Path) -> Run:
    with path.open() as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def load(experiment: str, env_id: str) -> dict[str, list[Run]]:
    groups: dict[str, list[Run]] = defaultdict(list)
    for path in sorted((RUNS_DIR / experiment).glob(f"{env_id}__*/metrics.csv")):
        m = re.match(rf"{re.escape(env_id)}__(.+)__s\d+$", path.parent.name)
        if m:
            groups[m.group(1)].append(read_metrics(path))
    return groups


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--experiment", required=True)
    p.add_argument("--env-id", default="LunarLander-v3")
    a = p.parse_args()

    groups = load(a.experiment, a.env_id)
    if not groups:
        raise SystemExit(f"no runs under {RUNS_DIR / a.experiment} for {a.env_id}")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for label, runs in groups.items():
        n = min(len(d["update"]) for d in runs)
        x = runs[0]["global_step"][:n]
        for ax, col in zip(axes.flat, PANELS):
            y = np.stack([d[col][:n] for d in runs])
            line, = ax.plot(x, np.nanmean(y, 0), label=f"{label} (n={len(runs)})")
            ax.fill_between(x, np.nanmin(y, 0), np.nanmax(y, 0), color=line.get_color(), alpha=0.15)
    for ax, col in zip(axes.flat, PANELS):
        ax.set_title(col); ax.grid(alpha=0.3)
    axes[1, 0].set_xlabel("env steps"); axes[1, 1].set_xlabel("env steps")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"{a.experiment} sweep on {a.env_id}")
    fig.tight_layout()

    REPORTS_DIR.mkdir(exist_ok=True)
    path = REPORTS_DIR / f"sweep_{a.experiment}_{a.env_id}.png"
    fig.savefig(path, dpi=120)
    print("wrote", path)

    # final-performance table: mean of the last 10% of updates, per seed, then mean +- std
    print(f"\n{'setting':<32} final return (mean ± std over seeds)")
    for label, runs in groups.items():
        finals = [d["episodic_return"][-max(1, len(d["update"]) // 10):].mean() for d in runs]
        print(f"{label:<32} {np.mean(finals):8.1f} ± {np.std(finals):.1f}")


if __name__ == "__main__":
    main()
