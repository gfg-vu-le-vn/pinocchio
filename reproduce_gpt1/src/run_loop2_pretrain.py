"""Loop 2 medium-model gates and tiny-corpus pretraining."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch

from dataset import build_pretrain_dataloader, build_token_stream, load_repaired_corpus_text
from scaling import LOOP_2_TINY
from tokenizer import load_gpt1_tokenizer
from train_pretrain import PretrainConfig, overfit_one_batch, run_phase7_pretrain


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "repaired"
REPORT_DIR = PROJECT_ROOT / "reports" / "loop_2"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"


def token_slices(tokenizer) -> tuple[list[int], list[int]]:
    train = build_token_stream(load_repaired_corpus_text(DATA_DIR / "wikitext2_train.repaired.jsonl"), tokenizer)
    valid = build_token_stream(load_repaired_corpus_text(DATA_DIR / "wikitext2_validation.repaired.jsonl"), tokenizer)
    n = LOOP_2_TINY.pretrain_tokens
    if len(train) < n or len(valid) < n:
        raise ValueError("WikiText-2 is too short for Loop 2's 50k-token train/validation slices")
    return train[:n], valid[:n]


def run_gate() -> None:
    torch.manual_seed(0)
    tokenizer = load_gpt1_tokenizer()
    train_ids, _ = token_slices(tokenizer)
    config = LOOP_2_TINY.model_config(len(tokenizer), dropout=0.0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader = build_pretrain_dataloader(train_ids, config.block_size, batch_size=1, shuffle=False)
    batch = {name: value.to(device) for name, value in next(iter(loader)).items()}
    from model import GPT
    model = GPT(config).to(device)
    with torch.no_grad():
        initial = model(batch["input_ids"], batch["labels"]).loss.item()
    result = overfit_one_batch(model, batch, steps=800, lr=1e-3)
    final = result.final_loss
    report = {
        "model": "medium: 6 layers, 6 heads, width 384",
        "train_tokens": len(train_ids),
        "initial_loss": initial,
        "expected_initial_loss": math.log(len(tokenizer)),
        "final_overfit_loss": final,
        "passed": final < 0.1,
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "phase_6_gate.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not report["passed"]:
        raise RuntimeError(f"Loop 2 Phase 6 gate failed: final loss {final:.6f}")
    print(json.dumps(report, indent=2))


def run_train() -> None:
    tokenizer = load_gpt1_tokenizer()
    train_ids, valid_ids = token_slices(tokenizer)
    config = LOOP_2_TINY.model_config(len(tokenizer))
    run_phase7_pretrain(
        model_config=config,
        pretrain_config=PretrainConfig(),
        train_token_ids=train_ids,
        valid_token_ids=valid_ids,
        checkpoint_path=CHECKPOINT_DIR / "loop2_medium_tiny_final.pt",
        best_checkpoint_path=CHECKPOINT_DIR / "loop2_medium_tiny_best.pt",
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        log_every=25,
        eval_every=100,
    )


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("gate", "train"), required=True)
    args = parser.parse_args()
    (run_gate if args.stage == "gate" else run_train)()


if __name__ == "__main__":
    main()
