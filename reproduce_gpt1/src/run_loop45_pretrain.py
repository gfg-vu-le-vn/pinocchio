"""Loop 4.5 pretraining: Loop 4's large model on full repaired BookCorpus."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from dataset import build_memmap_pretrain_dataloader, build_pretrain_dataloader
from model import GPT
from prepare_loop45_data import METADATA, TOKEN_CACHE
from run_loop3_pretrain import DATA_DIR as LOOP3_DATA_DIR, stream_file
from scaling import LOOP_4_5
from tokenizer import load_gpt1_tokenizer
from train_pretrain import PretrainConfig, evaluate_perplexity, load_checkpoint, overfit_one_batch, run_phase7_pretrain


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
REPORT_DIR = PROJECT_ROOT / "reports" / "loop_4_5"
VALIDATION = LOOP3_DATA_DIR / "wikitext103_validation.repaired.jsonl"


def data_metadata() -> dict:
    if not TOKEN_CACHE.is_file() or not METADATA.is_file():
        raise FileNotFoundError("prepare Loop 4.5 repair and token-cache stages first")
    metadata = json.loads(METADATA.read_text(encoding="utf-8"))
    expected_bytes = metadata["bpe_tokens"] * 4
    if TOKEN_CACHE.stat().st_size != expected_bytes:
        raise RuntimeError(f"token cache size mismatch: expected {expected_bytes}, found {TOKEN_CACHE.stat().st_size}")
    return metadata


def bookcorpus_validation_stream(metadata: dict) -> list[int]:
    tokens = np.memmap(TOKEN_CACHE, dtype="<i4", mode="r", shape=(metadata["bpe_tokens"],))
    start = metadata["train_bpe_tokens"]
    stop = start + metadata["validation_bpe_tokens"]
    held_out = tokens[start:stop].astype(np.int64).tolist()
    del tokens
    return held_out


def external_validation_stream(tokenizer) -> list[int]:
    return stream_file(VALIDATION, tokenizer)


def run_gate() -> None:
    torch.manual_seed(0)
    tokenizer = load_gpt1_tokenizer()
    metadata = data_metadata()
    config = LOOP_4_5.model_config(len(tokenizer), dropout=0.0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader = build_memmap_pretrain_dataloader(
        TOKEN_CACHE, metadata["train_bpe_tokens"], config.block_size, batch_size=1, shuffle=False
    )
    batch = {name: value.to(device) for name, value in next(iter(loader)).items()}
    model = GPT(config).to(device)
    with torch.no_grad():
        initial = model(batch["input_ids"], batch["labels"]).loss.item()
    result = overfit_one_batch(model, batch, steps=800, lr=1e-3)
    report = {
        "train_tokens": metadata["train_bpe_tokens"],
        "initial_loss": initial,
        "expected_initial_loss": math.log(len(tokenizer)),
        "final_overfit_loss": result.final_loss,
        "passed": result.final_loss < 0.1,
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "phase_6_gate.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not report["passed"]:
        raise RuntimeError(f"Loop 4.5 Phase 6 gate failed: final loss {result.final_loss:.6f}")
    print(json.dumps(report, indent=2), flush=True)


def run_train() -> None:
    tokenizer = load_gpt1_tokenizer()
    metadata = data_metadata()
    model_config = LOOP_4_5.model_config(len(tokenizer))
    valid_ids = bookcorpus_validation_stream(metadata)
    external_ids = external_validation_stream(tokenizer)
    print(f"loop4_5_train_tokens={metadata['train_bpe_tokens']:,}", flush=True)
    print(f"loop4_5_bookcorpus_valid_tokens={len(valid_ids):,}", flush=True)
    print(f"loop4_5_external_wikitext_valid_tokens={len(external_ids):,}", flush=True)
    train_chunks = metadata["train_bpe_tokens"] // (model_config.block_size + 1)
    one_pass_steps = math.ceil(train_chunks / PretrainConfig().batch_size)
    print(f"loop4_5_one_pass_steps={one_pass_steps:,}", flush=True)
    run_phase7_pretrain(
        model_config=model_config,
        pretrain_config=PretrainConfig(),
        train_token_ids=None,
        train_token_path=TOKEN_CACHE,
        train_token_count=metadata["train_bpe_tokens"],
        valid_token_ids=valid_ids,
        checkpoint_path=CHECKPOINT_DIR / "loop4_5_large_bookcorpus_final.pt",
        best_checkpoint_path=CHECKPOINT_DIR / "loop4_5_large_bookcorpus_best.pt",
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        log_every=100,
        eval_every=500,
        max_steps=one_pass_steps,
        early_stop_patience=None,
    )


def run_evaluate() -> None:
    """Reload both checkpoints and evaluate them on in- and out-of-domain text."""
    tokenizer = load_gpt1_tokenizer()
    metadata = data_metadata()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    streams = {
        "bookcorpus_validation": bookcorpus_validation_stream(metadata),
        "external_wikitext_validation": external_validation_stream(tokenizer),
    }
    report: dict[str, object] = {
        "selection_metric": "bookcorpus_validation_perplexity",
        "validation_tokens": {name: len(token_ids) for name, token_ids in streams.items()},
        "checkpoints": {},
    }
    for kind in ("best", "final"):
        path = CHECKPOINT_DIR / f"loop4_5_large_bookcorpus_{kind}.pt"
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model = load_checkpoint(path, device)
        metrics = {}
        for name, token_ids in streams.items():
            loader = build_pretrain_dataloader(
                token_ids,
                block_size=model.config.block_size,
                batch_size=PretrainConfig().batch_size,
                shuffle=False,
            )
            metrics[f"{name}_perplexity"] = evaluate_perplexity(model, loader, device)
        report["checkpoints"][kind] = {
            "path": str(path.relative_to(PROJECT_ROOT)),
            "step": checkpoint["step"],
            "model_config": checkpoint["model_config"],
            **metrics,
        }
        del model
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    output = REPORT_DIR / "checkpoint_evaluation.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("gate", "train", "evaluate"), required=True)
    args = parser.parse_args()
    {"gate": run_gate, "train": run_train, "evaluate": run_evaluate}[args.stage]()
