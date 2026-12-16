"""Completion audit for Loop 4.5 artifacts and documentation."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from finetune_dataset import TASK_FORMAT
from prepare_loop45_data import METADATA, TOKEN_CACHE


ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "reports" / "loop_4_5"


def main() -> None:
    metadata = json.loads(METADATA.read_text(encoding="utf-8"))
    assert metadata["bpe_tokens"] == 724_611_360
    assert metadata["train_bpe_tokens"] == 724_366_347
    assert metadata["validation_bpe_tokens"] == 244_971
    assert metadata["unused_trailing_tokens"] == 42
    assert metadata["train_packed_chunks"] == 5_615_243
    assert metadata["validation_packed_chunks"] == 1_899
    assert (
        metadata["train_bpe_tokens"]
        + metadata["validation_bpe_tokens"]
        + metadata["unused_trailing_tokens"]
        == metadata["bpe_tokens"]
    )
    assert TOKEN_CACHE.stat().st_size == metadata["bpe_tokens"] * 4

    evaluation = json.loads((REPORT / "checkpoint_evaluation.json").read_text(encoding="utf-8"))
    assert evaluation["selection_metric"] == "bookcorpus_validation_perplexity"
    assert evaluation["checkpoints"]["best"]["step"] == 82_500
    assert evaluation["checkpoints"]["final"]["step"] == 87_739
    for kind in ("best", "final"):
        row = evaluation["checkpoints"][kind]
        checkpoint_path = ROOT / row["path"]
        assert checkpoint_path.is_file()
        assert row["model_config"]["n_layer"] == 8
        assert row["model_config"]["n_head"] == 8
        assert row["model_config"]["n_embd"] == 512
        assert row["bookcorpus_validation_perplexity"] > 0
        assert row["external_wikitext_validation_perplexity"] > 0
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        assert payload["step"] == row["step"]
        assert payload["model_config"] == row["model_config"]

    pretrain_log = (REPORT / "pretrain.log").read_text(encoding="utf-8")
    assert "step=87700/87739" in pretrain_log
    assert "best valid perplexity: 10.40 @ step=82500" in pretrain_log
    assert "stopped early: False" in pretrain_log

    summary = json.loads((REPORT / "finetune" / "summary.json").read_text(encoding="utf-8"))
    for group in ("phase_08_8", "phase_08_9"):
        assert set(summary[group]) == set(TASK_FORMAT)
        for task, row in summary[group].items():
            assert row["exit_code"] == 0, (group, task, row)
            assert row["seed"] == 0
            assert row["result"]["epochs_run"] == 3
            log_path = ROOT / row["log"]
            assert log_path.is_file()
            epoch_lines = [
                line for line in log_path.read_text(encoding="utf-8").splitlines() if line.startswith("epoch=")
            ]
            assert len(epoch_lines) == 3, (group, task, epoch_lines)
    assert all("reused_from" in row for row in summary["phase_08_8"].values())
    assert all("reused_from" not in row for row in summary["phase_08_9"].values())
    expected_pretrained = {
        "cola": 0.13595019817274795,
        "sst2": 0.8922018348623854,
        "rte": 0.5664739884393064,
        "qnli": 0.7971732745961824,
        "mnli": 0.7477716468590832,
        "mrpc": 0.8145454545454546,
        "qqp": 0.7257469802924349,
        "stsb": 0.65935124647852,
    }
    for task, expected in expected_pretrained.items():
        scratch = summary["phase_08_8"][task]["result"]["valid_metric"]
        pretrained = summary["phase_08_9"][task]["result"]["valid_metric"]
        assert abs(pretrained - expected) < 1e-12, (task, pretrained, expected)
        assert pretrained > scratch, (task, scratch, pretrained)
    qqp_log = (ROOT / summary["phase_08_9"]["qqp"]["log"]).read_text(encoding="utf-8")
    assert "step=34074/34074" in qqp_log
    assert (REPORT / "finetune_runner.log").read_text(encoding="utf-8").rstrip().endswith("ALL_DONE")

    closure = (REPORT / "README.md").read_text(encoding="utf-8")
    assert "<!--" not in closure
    display_names = {
        "cola": "CoLA",
        "sst2": "SST-2",
        "rte": "RTE",
        "qnli": "QNLI",
        "mnli": "MNLI",
        "mrpc": "MRPC",
        "qqp": "QQP",
        "stsb": "STS-B",
    }
    for task in TASK_FORMAT:
        assert f"| {display_names[task]} |" in closure
    assert "87,739" in closure
    assert "82,500" in closure
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "Loop 4.5 (completed)" in readme
    assert "reports/loop_4_5/README.md" in readme
    print("Loop 4.5 completion audit passed", flush=True)


if __name__ == "__main__":
    main()
