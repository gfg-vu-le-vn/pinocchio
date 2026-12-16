"""Run Phase 8.10: pretrained RTE/MNLI fine-tunes without auxiliary LM loss."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRAINER = PROJECT_ROOT / "src" / "train_finetune.py"
CHECKPOINT = PROJECT_ROOT / "checkpoints" / "phase7_wikitext2_small_best.pt"
PHASE_89_DIR = PROJECT_ROOT / "reports" / "phase_08_8_09_leakage_free_rerun"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "phase_08_10_aux_lm_ablation"
TASKS = ("rte", "mnli")


def metric_from_log(path: Path) -> float:
    return float(ast.literal_eval(path.read_text(encoding="utf-8").strip().splitlines()[-1])["valid_metric"])


def main() -> None:
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(CHECKPOINT)
    if OUTPUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT_DIR}")
    OUTPUT_DIR.mkdir(parents=True)

    results: dict[str, dict[str, float]] = {}
    for task in TASKS:
        log_path = OUTPUT_DIR / f"{task}_lambda_0.log"
        command = [
            sys.executable, str(TRAINER), "--task", task, "--checkpoint", str(CHECKPOINT), "--lambda-aux", "0",
        ]
        print(f"START task={task} lambda_aux=0", flush=True)
        with log_path.open("w", encoding="utf-8") as log_file:
            completed = subprocess.run(command, cwd=PROJECT_ROOT / "src", stdout=log_file, stderr=subprocess.STDOUT)
        if completed.returncode != 0:
            raise RuntimeError(f"Phase 8.10 {task} failed; see {log_path}")
        results[task] = {
            "lambda_0_5": metric_from_log(PHASE_89_DIR / f"phase_08_9_{task}.log"),
            "lambda_0": metric_from_log(log_path),
        }
        results[task]["delta_lambda_0_minus_0_5"] = results[task]["lambda_0"] - results[task]["lambda_0_5"]
        (OUTPUT_DIR / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"DONE task={task}", flush=True)

    lines = [
        "# Phase 8.10: Auxiliary LM Loss Ablation", "",
        "Pretrained Phase 7 checkpoint, fixed three-epoch schedule, and strict leakage-free validation.", "",
        "| Task | Metric | λ = 0.5 | λ = 0 | Δ (0 − 0.5) |", "|---|---|---:|---:|---:|",
    ]
    metrics = {"rte": "accuracy", "mnli": "accuracy"}
    for task in TASKS:
        row = results[task]
        lines.append(f"| {task.upper()} | {metrics[task]} | {row['lambda_0_5']:.4f} | {row['lambda_0']:.4f} | {row['delta_lambda_0_minus_0_5']:+.4f} |")
    (OUTPUT_DIR / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
