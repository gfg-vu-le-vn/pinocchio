"""Rerun Phases 8.8 and 8.9 with strict leakage-free GLUE validation.

Runs one job at a time so the 11 GB GPU is never shared. Each job inherits
train_finetune.py's enforced fixed three-epoch schedule and required
``*.dedup.repaired.jsonl`` validation split.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


TASKS = ("cola", "sst2", "mrpc", "stsb", "qqp", "mnli", "qnli", "rte")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRAINER = PROJECT_ROOT / "src" / "train_finetune.py"
CHECKPOINT = PROJECT_ROOT / "checkpoints" / "phase7_wikitext2_small_best.pt"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "phase_08_8_09_leakage_free_rerun"


def run_phase(phase: str, checkpoint: Path | None, summary: dict[str, object]) -> None:
    for task in TASKS:
        command = [sys.executable, str(TRAINER), "--task", task]
        if checkpoint is not None:
            command.extend(("--checkpoint", str(checkpoint)))

        log_path = OUTPUT_DIR / f"{phase}_{task}.log"
        print(f"START phase={phase} task={task}", flush=True)
        with log_path.open("w", encoding="utf-8") as log_file:
            completed = subprocess.run(command, cwd=PROJECT_ROOT / "src", stdout=log_file, stderr=subprocess.STDOUT)

        entry = {"exit_code": completed.returncode, "log": str(log_path.relative_to(PROJECT_ROOT))}
        summary[phase][task] = entry
        (OUTPUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        if completed.returncode != 0:
            raise RuntimeError(f"{phase}/{task} failed; see {log_path}")
        print(f"DONE phase={phase} task={task}", flush=True)


def main() -> None:
    import argparse

    argparse.ArgumentParser(description=__doc__).parse_args()
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(f"Missing Phase 7 checkpoint: {CHECKPOINT}")
    if OUTPUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite prior rerun artifacts: {OUTPUT_DIR}")
    OUTPUT_DIR.mkdir(parents=True)

    summary: dict[str, object] = {"phase_08_8": {}, "phase_08_9": {}}
    (OUTPUT_DIR / "README.md").write_text(
        "# Phase 8.8/8.9 leakage-free rerun\n\n"
        "All results use train_finetune.py's fixed three epochs and strict leakage-free validation splits.\n",
        encoding="utf-8",
    )
    run_phase("phase_08_8", None, summary)
    run_phase("phase_08_9", CHECKPOINT, summary)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
