"""Loop 5 matched seed-0 scratch and pretrained full-GLUE transfers."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

from finetune_dataset import TASK_FORMAT


PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRAINER = PROJECT_ROOT / "src" / "train_finetune.py"
CHECKPOINT = PROJECT_ROOT / "checkpoints" / "loop5_real_bookcorpus_best.pt"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "loop_5" / "finetune"
SEED = 0


def read_result(log_path: Path) -> dict:
    lines = [line for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    result = ast.literal_eval(lines[-1])
    required = {"valid_metric", "metric_name", "epochs_run"}
    if not isinstance(result, dict) or not required <= result.keys():
        raise RuntimeError(f"Missing final metric record in {log_path}")
    return result


def run_group(name: str, checkpoint: Path | None, summary: dict) -> None:
    for task in TASK_FORMAT:
        if task in summary[name] and summary[name][task]["exit_code"] == 0:
            if "result" not in summary[name][task]:
                summary[name][task]["result"] = read_result(PROJECT_ROOT / summary[name][task]["log"])
                (OUTPUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            print(f"SKIP completed {name}/{task}", flush=True)
            continue

        micro_batch_size = 8 if task == "qqp" else 16
        command = [
            sys.executable,
            str(TRAINER),
            "--task",
            task,
            "--seed",
            str(SEED),
            "--micro-batch-size",
            str(micro_batch_size),
        ]
        command.extend(("--model-tier", "real") if checkpoint is None else ("--checkpoint", str(checkpoint)))
        log_path = OUTPUT_DIR / f"{name}_{task}.log"
        print(f"START {name}/{task} microbatch={micro_batch_size}", flush=True)
        env = os.environ.copy()
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        with log_path.open("w", encoding="utf-8") as log:
            completed = subprocess.run(
                command,
                cwd=PROJECT_ROOT / "src",
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
            )
        summary[name][task] = {
            "exit_code": completed.returncode,
            "log": str(log_path.relative_to(PROJECT_ROOT)),
            "seed": SEED,
            "effective_batch_size": 32,
            "micro_batch_size": micro_batch_size,
            "command": command,
        }
        (OUTPUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        if completed.returncode:
            raise RuntimeError(f"{name}/{task} failed; see {log_path}")
        summary[name][task]["result"] = read_result(log_path)
        (OUTPUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"DONE {name}/{task}", flush=True)


def main() -> None:
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(f"Loop 5 checkpoint not ready: {CHECKPOINT}")
    if OUTPUT_DIR.exists():
        summary_path = OUTPUT_DIR / "summary.json"
        if not summary_path.is_file():
            raise FileExistsError(f"Refusing to use {OUTPUT_DIR} without a completion summary")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        OUTPUT_DIR.mkdir(parents=True)
        summary = {"phase_08_8": {}, "phase_08_9": {}}
    run_group("phase_08_8", None, summary)
    run_group("phase_08_9", CHECKPOINT, summary)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
