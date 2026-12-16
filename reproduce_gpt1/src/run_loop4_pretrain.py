"""Loop 4 pretraining: large model on Loop 3's repaired 20M-token corpus."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from dataset import build_pretrain_dataloader
from model import GPT
from run_loop3_pretrain import DATA_DIR, stream_file
from scaling import LOOP_4
from tokenizer import load_gpt1_tokenizer
from train_pretrain import PretrainConfig, overfit_one_batch, run_phase7_pretrain


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
REPORT_DIR = PROJECT_ROOT / "reports" / "loop_4"


def token_streams():
    """Reuse Loop 3's exact corpus so model size is the only scaled factor."""
    tokenizer = load_gpt1_tokenizer()
    train_ids = stream_file(DATA_DIR / "wikitext103_train.repaired.jsonl", tokenizer, LOOP_4.pretrain_tokens)
    valid_ids = stream_file(DATA_DIR / "wikitext103_validation.repaired.jsonl", tokenizer)
    return tokenizer, train_ids, valid_ids


def run_gate() -> None:
    torch.manual_seed(0)
    tokenizer, train_ids, _ = token_streams()
    config = LOOP_4.model_config(len(tokenizer), dropout=0.0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader = build_pretrain_dataloader(train_ids, config.block_size, batch_size=1, shuffle=False)
    batch = {name: value.to(device) for name, value in next(iter(loader)).items()}
    model = GPT(config).to(device)
    with torch.no_grad():
        initial = model(batch["input_ids"], batch["labels"]).loss.item()
    result = overfit_one_batch(model, batch, steps=800, lr=1e-3)
    report = {
        "train_tokens": len(train_ids),
        "initial_loss": initial,
        "expected_initial_loss": math.log(len(tokenizer)),
        "final_overfit_loss": result.final_loss,
        "passed": result.final_loss < 0.1,
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "phase_6_gate.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not report["passed"]:
        raise RuntimeError(f"Loop 4 Phase 6 gate failed: final loss {result.final_loss:.6f}")
    print(json.dumps(report, indent=2), flush=True)


def run_train() -> None:
    tokenizer, train_ids, valid_ids = token_streams()
    print(f"loop4_train_tokens={len(train_ids):,}", flush=True)
    print(f"loop4_valid_tokens={len(valid_ids):,}", flush=True)
    run_phase7_pretrain(
        model_config=LOOP_4.model_config(len(tokenizer)),
        pretrain_config=PretrainConfig(),
        train_token_ids=train_ids,
        valid_token_ids=valid_ids,
        checkpoint_path=CHECKPOINT_DIR / "loop4_large_wikitext103_final.pt",
        best_checkpoint_path=CHECKPOINT_DIR / "loop4_large_wikitext103_best.pt",
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        log_every=100,
        eval_every=500,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("gate", "train"), required=True)
    args = parser.parse_args()
    (run_gate if args.stage == "gate" else run_train)()
