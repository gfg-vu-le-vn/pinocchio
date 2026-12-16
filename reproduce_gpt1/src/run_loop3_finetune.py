"""Loop 3 Phase 8.8/8.9: full GLUE, medium model, WikiText-103 checkpoint."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from finetune_dataset import TASK_FORMAT


PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRAINER = PROJECT_ROOT / "src" / "train_finetune.py"
CHECKPOINT = PROJECT_ROOT / "checkpoints" / "loop3_medium_wikitext103_best.pt"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "loop_3" / "finetune"


def run_group(name: str, checkpoint: Path | None, summary: dict) -> None:
    for task in TASK_FORMAT:
        if task in summary[name] and summary[name][task]["exit_code"] == 0:
            print(f"SKIP completed {name}/{task}", flush=True)
            continue
        command = [sys.executable, str(TRAINER), "--task", task]
        command.extend(("--model-tier", "medium") if checkpoint is None else ("--checkpoint", str(checkpoint)))
        log_path = OUTPUT_DIR / f"{name}_{task}.log"
        print(f"START {name}/{task}", flush=True)
        with log_path.open("w", encoding="utf-8") as log:
            completed = subprocess.run(command, cwd=PROJECT_ROOT / "src", stdout=log, stderr=subprocess.STDOUT)
        summary[name][task] = {"exit_code": completed.returncode, "log": str(log_path.relative_to(PROJECT_ROOT))}
        (OUTPUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        if completed.returncode:
            raise RuntimeError(f"{name}/{task} failed; see {log_path}")


def main() -> None:
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(f"Loop 3 checkpoint not ready: {CHECKPOINT}")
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
