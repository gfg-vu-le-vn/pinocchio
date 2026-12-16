"""Completion audit for Loop 5 artifacts, invariants, and documentation."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from finetune_dataset import TASK_FORMAT
from run_loop5_pretrain import (
    BLOCK_SIZE,
    EFFECTIVE_BATCH_SIZE,
    EXPECTED_CACHE_SHA256,
    METADATA,
    MICRO_BATCH_SIZE,
    PROJECT_ROOT,
    REPORT_DIR,
    TOKEN_CACHE,
    data_metadata,
    packing,
)


def main() -> None:
    metadata = data_metadata()
    assert metadata["token_cache_sha256"] == EXPECTED_CACHE_SHA256
    assert TOKEN_CACHE.stat().st_size == metadata["bpe_tokens"] * 4
    packed = packing(metadata)
    assert packed == {
        "block_size": 512,
        "packed_stride": 513,
        "train_chunks": 1_412_020,
        "used_train_tokens": 724_366_260,
        "unused_train_boundary_tokens": 87,
        "validation_chunks": 477,
        "used_validation_tokens": 244_701,
        "unused_validation_tokens": 270,
        "inherited_trailing_tokens": 42,
        "total_unpacked_tokens": 399,
    }

    memory = json.loads((REPORT_DIR / "memory_probe.json").read_text(encoding="utf-8"))
    assert memory["passed"] is True
    assert memory["micro_batch_size"] == MICRO_BATCH_SIZE
    assert memory["effective_batch_size"] == EFFECTIVE_BATCH_SIZE
    assert memory["peak_reserved_bytes"] < memory["total_device_bytes"]

    gate = json.loads((REPORT_DIR / "phase_6_gate.json").read_text(encoding="utf-8"))
    assert gate["passed"] is True
    assert gate["cache_sha256"] == EXPECTED_CACHE_SHA256
    assert gate["model_parameters"] == 123_947_520
    assert abs(gate["initial_loss"] - gate["expected_initial_loss"]) < 0.25
    assert gate["final_overfit_loss"] < 0.1
    assert gate["roundtrip_max_abs_logit_diff"] == 0.0

    pretrain_log = (REPORT_DIR / "pretrain.log").read_text(encoding="utf-8")
    assert "total steps: 22,063" in pretrain_log
    assert "effective batch: 64, microbatch: 8" in pretrain_log
    assert '"shuffle_seed": 5005' in pretrain_log
    assert "stopped early: False" in pretrain_log

    evaluation = json.loads((REPORT_DIR / "checkpoint_evaluation.json").read_text(encoding="utf-8"))
    assert evaluation["selection_metric"] == "bookcorpus_validation_perplexity"
    assert evaluation["packing"] == packed
    assert evaluation["checkpoints"]["final"]["step"] == 22_063
    for kind in ("best", "final"):
        row = evaluation["checkpoints"][kind]
        checkpoint_path = PROJECT_ROOT / row["path"]
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        assert payload["step"] == row["step"]
        assert payload["model_config"] == row["model_config"]
        assert row["model_config"]["block_size"] == BLOCK_SIZE
        assert row["model_config"]["n_layer"] == 12
        assert row["model_config"]["n_head"] == 12
        assert row["model_config"]["n_embd"] == 768
        assert row["bookcorpus_validation_perplexity"] > 0
        assert row["external_wikitext_validation_perplexity"] > 0

    summary = json.loads((REPORT_DIR / "finetune" / "summary.json").read_text(encoding="utf-8"))
    for group in ("phase_08_8", "phase_08_9"):
        assert set(summary[group]) == set(TASK_FORMAT)
        for task, row in summary[group].items():
            assert row["exit_code"] == 0, (group, task, row)
            assert row["seed"] == 0
            assert row["effective_batch_size"] == 32
            assert row["micro_batch_size"] == (8 if task == "qqp" else 16)
            assert row["result"]["epochs_run"] == 3
            log_path = PROJECT_ROOT / row["log"]
            epoch_lines = [
                line for line in log_path.read_text(encoding="utf-8").splitlines() if line.startswith("epoch=")
            ]
            assert len(epoch_lines) == 3, (group, task, epoch_lines)
    assert (REPORT_DIR / "finetune_runner.log").read_text(encoding="utf-8").rstrip().endswith("ALL_DONE")

    closure = (REPORT_DIR / "README.md").read_text(encoding="utf-8")
    assert "<!--" not in closure
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    assert "Loop 5 (completed)" in readme
    assert "reports/loop_5/README.md" in readme
    print("Loop 5 completion audit passed", flush=True)


if __name__ == "__main__":
    main()
