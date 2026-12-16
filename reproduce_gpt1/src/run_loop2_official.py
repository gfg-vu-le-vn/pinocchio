"""Loop 2-R pretraining: medium model on the full Loop 1 WikiText-2 stream."""

from __future__ import annotations

from pathlib import Path

import torch

from dataset import build_token_stream, load_repaired_corpus_text
from scaling import LOOP_2
from tokenizer import load_gpt1_tokenizer
from train_pretrain import PretrainConfig, run_phase7_pretrain


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "repaired"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"


def main() -> None:
    tokenizer = load_gpt1_tokenizer()
    train_ids = build_token_stream(load_repaired_corpus_text(DATA_DIR / "wikitext2_train.repaired.jsonl"), tokenizer)
    valid_ids = build_token_stream(load_repaired_corpus_text(DATA_DIR / "wikitext2_validation.repaired.jsonl"), tokenizer)
    print(f"official_loop2_train_tokens={len(train_ids):,}", flush=True)
    print(f"official_loop2_valid_tokens={len(valid_ids):,}", flush=True)
    run_phase7_pretrain(
        model_config=LOOP_2.model_config(len(tokenizer)),
        pretrain_config=PretrainConfig(),
        train_token_ids=train_ids,
        valid_token_ids=valid_ids,
        checkpoint_path=CHECKPOINT_DIR / "loop2_medium_wikitext2_final.pt",
        best_checkpoint_path=CHECKPOINT_DIR / "loop2_medium_wikitext2_best.pt",
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        log_every=100,
        eval_every=500,
    )


if __name__ == "__main__":
    main()
