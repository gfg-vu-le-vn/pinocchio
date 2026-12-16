"""Loop 4 Phase 8.8/8.9: full GLUE, large model, WikiText-103 checkpoint."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from finetune_dataset import TASK_FORMAT


PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRAINER = PROJECT_ROOT / "src" / "train_finetune.py"
CHECKPOINT = PROJECT_ROOT / "checkpoints" / "loop4_large_wikitext103_best.pt"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "loop_4" / "finetune"
SEED = 0


def run_group(name: str, checkpoint: Path | None, summary: dict) -> None:
    for task in TASK_FORMAT:
        if task in summary[name] and summary[name][task]["exit_code"] == 0:
            print(f"SKIP completed {name}/{task}", flush=True)
            continue
        command = [sys.executable, str(TRAINER), "--task", task, "--seed", str(SEED)]
        command.extend(("--model-tier", "large") if checkpoint is None else ("--checkpoint", str(checkpoint)))
        # QQP's symmetric two-ordering graph exceeds the 11 GiB GPU at a
        # physical batch of 32. Two microbatches retain the paper's effective
        # batch, optimizer-step count, and LR schedule.
        if task == "qqp":
            command.extend(("--micro-batch-size", "16"))
        log_path = OUTPUT_DIR / f"{name}_{task}.log"
        print(f"START {name}/{task}", flush=True)
        env = os.environ.copy()
        # Variable sequence lengths can fragment the CUDA caching allocator;
        # expandable segments allow adjacent reserved blocks to grow together.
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
        }
        (OUTPUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        if completed.returncode:
            raise RuntimeError(f"{name}/{task} failed; see {log_path}")
        print(f"DONE {name}/{task}", flush=True)


def main() -> None:
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(f"Loop 4 checkpoint not ready: {CHECKPOINT}")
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
