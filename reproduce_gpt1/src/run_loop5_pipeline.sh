#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=/home/vule/projects/pinocchio/reproduce_gpt1
PYTHON_BIN=/home/vule/miniconda3/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "$PROJECT_ROOT"
test -w /media/vule/data/pinocchio

"$PYTHON_BIN" -u src/run_loop5_pretrain.py --stage train 2>&1 | tee -a reports/loop_5/pretrain.log
grep -q 'stopped early: False' reports/loop_5/pretrain.log
grep -q 'final checkpoint saved:' reports/loop_5/pretrain.log

"$PYTHON_BIN" -u src/run_loop5_pretrain.py --stage evaluate 2>&1 | tee reports/loop_5/checkpoint_evaluation.log
"$PYTHON_BIN" -u src/run_loop5_finetune.py 2>&1 | tee -a reports/loop_5/finetune_runner.log
