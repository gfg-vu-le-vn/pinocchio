"""Phase 18 -- scaling table, including the Chinchilla D/N ratio.

Hoffmann et al. (2022) found compute-optimal language-model training at roughly
**D/N = 20 tokens per parameter**. Below that a model is data-starved: the
parameters it already has are undertrained, so adding more cannot help. The
ratio is recorded per run because it explains *why* a capacity step did or did
not pay off, which a bare parameter count cannot.

GPT-2 predates Chinchilla and is itself far off that line -- the paper trained
1.542B parameters on roughly 10B tokens (D/N ~ 6.5) and reports that every model
"is still underfitting WebText". So being below 20 is faithful to the paper; the
point of recording it is to know which of capacity or data is the binding
constraint at each rung.

Usage:
    python -m src.scaling_report
"""

from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS = PROJECT_ROOT / "reports"
CHINCHILLA = 20


def collect() -> list[dict]:
    runs = []
    for p in sorted(REPORTS.glob("phase_07_train_loop*.json")):
        r = json.loads(p.read_text())
        N = r["parameters"]
        D = r["tokens_trained"]
        runs.append({
            "run": r["run"], "layers": r["config"]["n_layer"],
            "n_embd": r["config"]["n_embd"], "block": r["config"]["block_size"],
            "N": N, "D": D, "D_over_N": D / N,
            "pct_of_chinchilla": 100 * (D / N) / CHINCHILLA,
            "D_for_optimal": CHINCHILLA * N,
            "val_ppl": r["best_val_ppl"], "val_loss": r["best_val_loss"],
            "wall_h": r["wall_seconds"] / 3600,
            "tok_per_s": r["history"][-1]["tokens_per_sec"],
            "eff_batch": r["effective_batch_tokens"],
        })
    return runs


def main() -> int:
    runs = collect()
    if not runs:
        print("no training reports found"); return 1

    L = ["# Phase 18 — Scaling, with Chinchilla D/N", "",
         "Compute-optimal training sits near **D/N = 20** tokens per parameter",
         "(Hoffmann et al. 2022). Below that the model is data-starved: its existing",
         "parameters are undertrained, so adding more cannot help. GPT-2 itself is far",
         "below the line — roughly 1.542B parameters on ~10B tokens, D/N ≈ 6.5 — and the",
         "paper states every model \"is still underfitting WebText\". Being under 20 is",
         "therefore faithful; the ratio is recorded to show *which* resource binds.", "",
         "| Run | Layers | N params | D tokens | D/N | % of 20 | D for D/N=20 | Val ppl | GPU h |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in runs:
        L.append(f"| {r['run']} | {r['layers']} | {r['N']:,} | {r['D']:,} | "
                 f"**{r['D_over_N']:.2f}** | {r['pct_of_chinchilla']:.1f}% | "
                 f"{r['D_for_optimal']:,} | {r['val_ppl']:.2f} | {r['wall_h']:.2f} |")

    L += ["", "## Controlled comparisons", ""]
    by = {r["run"]: r for r in runs}

    def cmp(a, b, label, kind):
        if a in by and b in by:
            ra, rb = by[a], by[b]
            d = 100 * (ra["val_ppl"] - rb["val_ppl"]) / ra["val_ppl"]
            L.append(f"- **{label}** ({kind}): {ra['val_ppl']:.2f} → {rb['val_ppl']:.2f} "
                     f"= **{d:.1f}% better**; D/N {ra['D_over_N']:.2f} → {rb['D_over_N']:.2f}")

    cmp("loop2_full", "loop3_full", "capacity at fixed data", "4L→6L, 100M tokens")
    cmp("loop3_full", "loop4_full", "data at fixed capacity", "6L, 100M→500M tokens")
    cmp("loop1_full", "loop2_full", "data at fixed capacity", "4L, 10M→100M tokens")
    cmp("loop4_full", "loop5_full", "capacity at fixed data", "6L→12L, 500M tokens")
    cmp("loop6_full", "loop7_full", "capacity at fixed data", "12L→24L, 2B tokens")

    L += ["", "## Reading the ratio", "",
          "A capacity step that *lowers* D/N is moving away from compute-optimal: the",
          "larger model has proportionally less data than the smaller one it is being",
          "compared against. When that happens, a weak capacity result says nothing about",
          "capacity — it says the experiment was under-resourced.", ""]
    for a, b in (("loop4_full", "loop5_full"), ("loop6_full", "loop7_full")):
        if a in by and b in by:
            ra, rb = by[a], by[b]
            arrow = "DOWN" if rb["D_over_N"] < ra["D_over_N"] else "up"
            L.append(f"- {a} → {b}: N {ra['N']:,} → {rb['N']:,}, "
                     f"D/N {ra['D_over_N']:.2f} → {rb['D_over_N']:.2f} (**{arrow}**)")
    L.append("")

    out = REPORTS / "phase_18_scaling.md"
    out.write_text("\n".join(L) + "\n")
    (REPORTS / "phase_18_scaling.json").write_text(json.dumps(runs, indent=2) + "\n")
    print("\n".join(L))
    print(f"\n-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
