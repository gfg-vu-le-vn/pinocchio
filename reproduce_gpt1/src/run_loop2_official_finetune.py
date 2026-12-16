"""Loop 2-R Phase 8.8/8.9: medium model with full GLUE training data."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from finetune_dataset import TASK_FORMAT


PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRAINER = PROJECT_ROOT / "src" / "train_finetune.py"
CHECKPOINT = PROJECT_ROOT / "checkpoints" / "loop2_medium_wikitext2_best.pt"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "loop_2_official" / "finetune"


def run_group(name: str, checkpoint: Path | None, summary: dict) -> None:
    for task in TASK_FORMAT:
        command = [sys.executable, str(TRAINER), "--task", task]
        if checkpoint is None:
            command.extend(("--model-tier", "medium"))
        else:
            command.extend(("--checkpoint", str(checkpoint)))
        log_path = OUTPUT_DIR / f"{name}_{task}.log"
        print(f"START {name}/{task}", flush=True)
        with log_path.open("w", encoding="utf-8") as log:
            completed = subprocess.run(command, cwd=PROJECT_ROOT / "src", stdout=log, stderr=subprocess.STDOUT)
        summary[name][task] = {"exit_code": completed.returncode, "log": str(log_path.relative_to(PROJECT_ROOT))}
        (OUTPUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        if completed.returncode:
            raise RuntimeError(f"{name}/{task} failed; see {log_path}")
        print(f"DONE {name}/{task}", flush=True)


def main() -> None:
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(f"Loop 2-R checkpoint not ready: {CHECKPOINT}")
    if OUTPUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT_DIR}")
    OUTPUT_DIR.mkdir(parents=True)
    summary = {"phase_08_8": {}, "phase_08_9": {}}
    run_group("phase_08_8", None, summary)
    run_group("phase_08_9", CHECKPOINT, summary)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
