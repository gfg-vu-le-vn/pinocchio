"""Loop 3 pretraining: medium model, 20M-token repaired WikiText-103 subset."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from dataset import ARTICLE_TITLE_RE, build_pretrain_dataloader
from model import GPT
from scaling import LOOP_3
from tokenizer import load_gpt1_tokenizer
from train_pretrain import PretrainConfig, overfit_one_batch, run_phase7_pretrain


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "repaired" / "loop3_medium_wikitext103"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
REPORT_DIR = PROJECT_ROOT / "reports" / "loop_3"


def stream_file(path: Path, tokenizer, max_tokens: int | None = None) -> list[int]:
    """Tokenize bounded line batches instead of materializing one giant string.

    A single 20M-token `tokenizer.encode(huge_string)` peaks at many GB of
    temporary memory and was killed before the CUDA gate began. Newlines make
    line-batch tokenization semantically equivalent for this packed corpus;
    article boundaries retain the explicit `<bos>` reset marker.
    """
    token_ids: list[int] = []
    texts: list[str] = []

    def flush() -> bool:
        nonlocal texts
        if not texts:
            return False
        encoded = tokenizer(texts, add_special_tokens=False)["input_ids"]
        for ids in encoded:
            remaining = None if max_tokens is None else max_tokens - len(token_ids)
            if remaining is not None and remaining <= 0:
                texts = []
                return True
            token_ids.extend(ids if remaining is None else ids[:remaining])
        texts = []
        return max_tokens is not None and len(token_ids) >= max_tokens

    with path.open("r", encoding="utf-8") as f:
        for raw in f:
            text = json.loads(raw)["text"]
            prefix = "<bos>\n" if ARTICLE_TITLE_RE.match(text) else ""
            texts.append(prefix + text + "\n")
            if len(texts) == 512 and flush():
                break
        else:
            flush()
    return token_ids


def token_streams():
    tokenizer = load_gpt1_tokenizer()
    train_ids = stream_file(DATA_DIR / "wikitext103_train.repaired.jsonl", tokenizer, LOOP_3.pretrain_tokens)
    valid_ids = stream_file(DATA_DIR / "wikitext103_validation.repaired.jsonl", tokenizer)
    return tokenizer, train_ids, valid_ids


def run_gate() -> None:
    torch.manual_seed(0)
    tokenizer, train_ids, _ = token_streams()
    config = LOOP_3.model_config(len(tokenizer), dropout=0.0)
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
        raise RuntimeError(f"Loop 3 Phase 6 gate failed: final loss {result.final_loss:.6f}")
    print(json.dumps(report, indent=2), flush=True)


def run_train() -> None:
    tokenizer, train_ids, valid_ids = token_streams()
    print(f"loop3_train_tokens={len(train_ids):,}", flush=True)
    print(f"loop3_valid_tokens={len(valid_ids):,}", flush=True)
    run_phase7_pretrain(
        model_config=LOOP_3.model_config(len(tokenizer)),
        pretrain_config=PretrainConfig(),
        train_token_ids=train_ids,
        valid_token_ids=valid_ids,
        checkpoint_path=CHECKPOINT_DIR / "loop3_medium_wikitext103_final.pt",
        best_checkpoint_path=CHECKPOINT_DIR / "loop3_medium_wikitext103_best.pt",
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        log_every=100,
        eval_every=500,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("gate", "train"), required=True)
    args = parser.parse_args()
    (run_gate if args.stage == "gate" else run_train)()
