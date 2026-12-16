"""Loop 5: paper-like 12x12x768/context-512 model on repaired BookCorpus."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler

from dataset import MemmapPretrainChunkDataset, build_memmap_pretrain_dataloader, build_pretrain_dataloader
from model import GPT
from prepare_loop45_data import METADATA, TOKEN_CACHE
from run_loop3_pretrain import DATA_DIR as LOOP3_DATA_DIR, stream_file
from scaling import LOOP_5
from tokenizer import load_gpt1_tokenizer
from train_pretrain import (
    PretrainConfig,
    build_optimizer,
    evaluate_perplexity,
    load_checkpoint,
    lr_at_step,
    overfit_one_batch,
    save_checkpoint,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
REPORT_DIR = PROJECT_ROOT / "reports" / "loop_5"
EXTERNAL_VALIDATION = LOOP3_DATA_DIR / "wikitext103_validation.repaired.jsonl"
BLOCK_SIZE = 512
PACKED_STRIDE = BLOCK_SIZE + 1
EFFECTIVE_BATCH_SIZE = 64
MICRO_BATCH_SIZE = 8
SHUFFLE_SEED = 5_005
EXPECTED_CACHE_SHA256 = "07134c5351423848ff6a708cdf4b085e895f63ace9af37f32e19c764529ac9a1"
# The full Adam/RNG recovery payload is roughly 1.5 GB and is rewritten
# periodically, so keep it with the large-data cache on the HDD rather than
# wearing the system SSD.
RECOVERY_CHECKPOINT = TOKEN_CACHE.parent / "loop5_real_bookcorpus_recovery.pt"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def data_metadata(*, verify_hash: bool = False) -> dict:
    if not TOKEN_CACHE.is_file() or not METADATA.is_file():
        raise FileNotFoundError("Loop 4.5's repaired token cache is required for Loop 5")
    metadata = json.loads(METADATA.read_text(encoding="utf-8"))
    expected_bytes = metadata["bpe_tokens"] * 4
    if TOKEN_CACHE.stat().st_size != expected_bytes:
        raise RuntimeError(f"token cache size mismatch: expected {expected_bytes}, found {TOKEN_CACHE.stat().st_size}")
    if metadata["token_cache_sha256"] != EXPECTED_CACHE_SHA256:
        raise RuntimeError("metadata records an unexpected Loop 4.5 cache hash")
    if verify_hash:
        actual = sha256(TOKEN_CACHE)
        if actual != EXPECTED_CACHE_SHA256:
            raise RuntimeError(f"token cache hash mismatch: expected {EXPECTED_CACHE_SHA256}, found {actual}")
    return metadata


def packing(metadata: dict) -> dict[str, int]:
    train_tokens = metadata["train_bpe_tokens"]
    validation_tokens = metadata["validation_bpe_tokens"]
    train_chunks, unused_train = divmod(train_tokens, PACKED_STRIDE)
    validation_chunks, unused_validation = divmod(validation_tokens, PACKED_STRIDE)
    return {
        "block_size": BLOCK_SIZE,
        "packed_stride": PACKED_STRIDE,
        "train_chunks": train_chunks,
        "used_train_tokens": train_chunks * PACKED_STRIDE,
        "unused_train_boundary_tokens": unused_train,
        "validation_chunks": validation_chunks,
        "used_validation_tokens": validation_chunks * PACKED_STRIDE,
        "unused_validation_tokens": unused_validation,
        "inherited_trailing_tokens": metadata["unused_trailing_tokens"],
        "total_unpacked_tokens": unused_train + unused_validation + metadata["unused_trailing_tokens"],
    }


def bookcorpus_validation_stream(metadata: dict) -> list[int]:
    tokens = np.memmap(TOKEN_CACHE, dtype="<i4", mode="r", shape=(metadata["bpe_tokens"],))
    start = metadata["train_bpe_tokens"]
    stop = start + metadata["validation_bpe_tokens"]
    held_out = tokens[start:stop].astype(np.int64).tolist()
    del tokens
    return held_out


def external_validation_stream(tokenizer) -> list[int]:
    return stream_file(EXTERNAL_VALIDATION, tokenizer)


class FixedPermutationSampler(Sampler[int]):
    """Regenerable one-pass order with an exact starting example offset."""

    def __init__(self, size: int, start: int, seed: int) -> None:
        if not 0 <= start <= size:
            raise ValueError(f"sampler start must be in [0, {size}], got {start}")
        generator = torch.Generator().manual_seed(seed)
        self.indices = torch.randperm(size, generator=generator)
        self.start = start

    def __iter__(self):
        yield from map(int, self.indices[self.start :].numpy())

    def __len__(self) -> int:
        return len(self.indices) - self.start


def save_recovery_checkpoint(
    path: Path,
    model: GPT,
    optimizer: torch.optim.Optimizer,
    completed_steps: int,
    best_valid_ppl: float,
    best_step: int,
    train_chunks: int,
    total_steps: int,
) -> None:
    """Atomically save everything needed to continue the same stochastic run."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "model_config": model.config.__dict__,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "completed_steps": completed_steps,
            "best_valid_ppl": best_valid_ppl,
            "best_step": best_step,
            "train_chunks": train_chunks,
            "total_steps": total_steps,
            "shuffle_seed": SHUFFLE_SEED,
            "cpu_rng_state": torch.get_rng_state(),
            "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        },
        temporary,
    )
    os.replace(temporary, path)


def save_model_checkpoint_atomic(path: Path, model: GPT, step: int) -> None:
    """Keep the prior complete model checkpoint until its replacement is durable."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    save_checkpoint(temporary, model, step=step, epoch=0)
    os.replace(temporary, path)


def run_memory_probe() -> None:
    torch.manual_seed(0)
    tokenizer = load_gpt1_tokenizer()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Loop 5 memory probe requires CUDA")
    model = GPT(LOOP_5.model_config(len(tokenizer), block_size=BLOCK_SIZE)).to(device)
    optimizer = build_optimizer(model, PretrainConfig())
    input_ids = torch.randint(0, len(tokenizer), (MICRO_BATCH_SIZE, BLOCK_SIZE), device=device)
    labels = torch.randint(0, len(tokenizer), (MICRO_BATCH_SIZE, BLOCK_SIZE), device=device)
    torch.cuda.reset_peak_memory_stats()
    optimizer.zero_grad()
    loss = model(input_ids, labels).loss
    loss.backward()
    optimizer.step()
    torch.cuda.synchronize()
    report = {
        "device": torch.cuda.get_device_name(device),
        "model_parameters": model.num_parameters,
        "block_size": BLOCK_SIZE,
        "effective_batch_size": EFFECTIVE_BATCH_SIZE,
        "micro_batch_size": MICRO_BATCH_SIZE,
        "gradient_accumulation_steps": EFFECTIVE_BATCH_SIZE // MICRO_BATCH_SIZE,
        "probe_loss": loss.item(),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "total_device_bytes": torch.cuda.get_device_properties(device).total_memory,
    }
    report["passed"] = report["peak_reserved_bytes"] < report["total_device_bytes"] * 0.9
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "memory_probe.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not report["passed"]:
        raise RuntimeError(f"Loop 5 memory probe left insufficient headroom: {report}")
    print(json.dumps(report, indent=2), flush=True)


def run_gate() -> None:
    torch.manual_seed(0)
    tokenizer = load_gpt1_tokenizer()
    metadata = data_metadata(verify_hash=True)
    packed = packing(metadata)
    config = LOOP_5.model_config(len(tokenizer), block_size=BLOCK_SIZE, dropout=0.0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader = build_memmap_pretrain_dataloader(
        TOKEN_CACHE, packed["used_train_tokens"], BLOCK_SIZE, batch_size=1, shuffle=False
    )
    batch = {name: value.to(device) for name, value in next(iter(loader)).items()}
    model = GPT(config).to(device)
    model.eval()
    with torch.no_grad():
        initial = model(batch["input_ids"], batch["labels"]).loss.item()
    result = overfit_one_batch(model, batch, steps=800, lr=1e-3)

    gate_checkpoint = CHECKPOINT_DIR / "loop5_real_bookcorpus_gate_roundtrip.pt"
    model.eval()
    with torch.no_grad():
        reference_logits = model(batch["input_ids"]).logits
    save_checkpoint(gate_checkpoint, model, step=800, epoch=0)
    reloaded = load_checkpoint(gate_checkpoint, device)
    reloaded.eval()
    with torch.no_grad():
        reloaded_logits = reloaded(batch["input_ids"]).logits
    roundtrip_max_abs_diff = (reference_logits - reloaded_logits).abs().max().item()

    report = {
        "cache_sha256": EXPECTED_CACHE_SHA256,
        "packing": packed,
        "model_parameters": model.num_parameters,
        "model_config": config.__dict__,
        "initial_loss": initial,
        "expected_initial_loss": math.log(len(tokenizer)),
        "final_overfit_loss": result.final_loss,
        "checkpoint": str(gate_checkpoint.relative_to(PROJECT_ROOT)),
        "roundtrip_max_abs_logit_diff": roundtrip_max_abs_diff,
    }
    report["passed"] = (
        abs(initial - report["expected_initial_loss"]) < 0.25
        and result.final_loss < 0.1
        and roundtrip_max_abs_diff == 0.0
    )
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "phase_6_gate.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not report["passed"]:
        raise RuntimeError(f"Loop 5 trainability gate failed: {report}")
    print(json.dumps(report, indent=2), flush=True)


def run_train() -> None:
    tokenizer = load_gpt1_tokenizer()
    metadata = data_metadata(verify_hash=True)
    packed = packing(metadata)
    model_config = LOOP_5.model_config(len(tokenizer), block_size=BLOCK_SIZE)
    valid_ids = bookcorpus_validation_stream(metadata)
    train_chunks = packed["train_chunks"]
    one_pass_steps = math.ceil(train_chunks / EFFECTIVE_BATCH_SIZE)
    pretrain_config = PretrainConfig(batch_size=EFFECTIVE_BATCH_SIZE)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    model = GPT(model_config).to(device)
    optimizer = build_optimizer(model, pretrain_config)

    completed_steps = 0
    best_valid_ppl = math.inf
    best_step = 0
    resumed = False
    if RECOVERY_CHECKPOINT.is_file():
        recovery = torch.load(RECOVERY_CHECKPOINT, map_location=device, weights_only=False)
        invariants = {
            "model_config": model_config.__dict__,
            "train_chunks": train_chunks,
            "total_steps": one_pass_steps,
            "shuffle_seed": SHUFFLE_SEED,
        }
        for key, expected in invariants.items():
            if recovery[key] != expected:
                raise RuntimeError(f"recovery checkpoint {key} mismatch: {recovery[key]} != {expected}")
        model.load_state_dict(recovery["model_state_dict"])
        optimizer.load_state_dict(recovery["optimizer_state_dict"])
        completed_steps = recovery["completed_steps"]
        best_valid_ppl = recovery["best_valid_ppl"]
        best_step = recovery["best_step"]
        torch.set_rng_state(recovery["cpu_rng_state"].cpu())
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(recovery["cuda_rng_state_all"])
        resumed = True
        del recovery
        if device.type == "cuda":
            torch.cuda.empty_cache()

    completed_examples = min(completed_steps * EFFECTIVE_BATCH_SIZE, train_chunks)
    dataset = MemmapPretrainChunkDataset(TOKEN_CACHE, packed["used_train_tokens"], BLOCK_SIZE)
    sampler = FixedPermutationSampler(train_chunks, completed_examples, SHUFFLE_SEED)
    loader_generator = torch.Generator().manual_seed(91_005)
    train_loader = DataLoader(
        dataset,
        batch_size=EFFECTIVE_BATCH_SIZE,
        sampler=sampler,
        generator=loader_generator,
    )
    valid_loader = build_pretrain_dataloader(
        valid_ids, block_size=BLOCK_SIZE, batch_size=MICRO_BATCH_SIZE, shuffle=False
    )

    print(
        json.dumps(
            {
                "packing": packed,
                "one_pass_steps": one_pass_steps,
                "shuffle_seed": SHUFFLE_SEED,
                "resumed": resumed,
                "completed_steps_at_start": completed_steps,
                "completed_examples_at_start": completed_examples,
                "remaining_examples": len(sampler),
            },
            indent=2,
        ),
        flush=True,
    )
    print(f"device: {device}", flush=True)
    print(f"model params: {model.num_parameters:,}", flush=True)
    print(f"train chunks: {train_chunks:,}, valid chunks: {len(valid_loader.dataset):,}", flush=True)
    print(f"total steps: {one_pass_steps:,}", flush=True)
    print(f"effective batch: {EFFECTIVE_BATCH_SIZE}, microbatch: {MICRO_BATCH_SIZE}", flush=True)

    if not resumed:
        initial_valid_ppl = evaluate_perplexity(model, valid_loader, device)
        best_valid_ppl = initial_valid_ppl
        print(f"initial (untrained) valid perplexity: {initial_valid_ppl:,.2f}", flush=True)
    else:
        print(
            f"resuming exact state after {completed_steps:,} updates "
            f"(best valid_ppl={best_valid_ppl:,.2f} @ step={best_step:,})",
            flush=True,
        )

    model.train()
    for batch in train_loader:
        lr = lr_at_step(completed_steps, one_pass_steps, pretrain_config)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad()
        full_examples = batch["labels"].shape[0]
        batch_loss = torch.zeros((), device=device)
        for start in range(0, full_examples, MICRO_BATCH_SIZE):
            stop = min(start + MICRO_BATCH_SIZE, full_examples)
            input_ids = batch["input_ids"][start:stop].to(device)
            labels = batch["labels"][start:stop].to(device)
            micro_loss = model(input_ids, labels).loss
            weight = (stop - start) / full_examples
            (weight * micro_loss).backward()
            batch_loss += weight * micro_loss.detach()
        optimizer.step()
        completed_steps += 1
        loss_value = batch_loss.item()

        if completed_steps % 25 == 0 or completed_steps == one_pass_steps:
            print(
                f"epoch=0 step={completed_steps}/{one_pass_steps} lr={lr:.3e} train_loss={loss_value:.4f}",
                flush=True,
            )
        if completed_steps % 125 == 0 or completed_steps == one_pass_steps:
            valid_ppl = evaluate_perplexity(model, valid_loader, device)
            print(
                f"  -- eval @ step={completed_steps}: train_ppl~={math.exp(loss_value):,.2f} "
                f"valid_ppl={valid_ppl:,.2f}",
                flush=True,
            )
            if valid_ppl < best_valid_ppl:
                best_valid_ppl, best_step = valid_ppl, completed_steps
                best_path = CHECKPOINT_DIR / "loop5_real_bookcorpus_best.pt"
                save_model_checkpoint_atomic(best_path, model, step=completed_steps)
                print(f"    new best valid_ppl={best_valid_ppl:,.2f} -> saved {best_path}", flush=True)
            save_recovery_checkpoint(
                RECOVERY_CHECKPOINT,
                model,
                optimizer,
                completed_steps,
                best_valid_ppl,
                best_step,
                train_chunks,
                one_pass_steps,
            )
            print(f"    recovery state saved after step={completed_steps}", flush=True)
            model.train()
        if completed_steps >= one_pass_steps:
            break

    final_path = CHECKPOINT_DIR / "loop5_real_bookcorpus_final.pt"
    save_model_checkpoint_atomic(final_path, model, step=completed_steps)
    final_valid_ppl = evaluate_perplexity(model, valid_loader, device)
    print(f"final valid perplexity: {final_valid_ppl:,.2f}", flush=True)
    print(f"best valid perplexity: {best_valid_ppl:,.2f} @ step={best_step}", flush=True)
    print("stopped early: False", flush=True)
    print(f"final checkpoint saved: {final_path}", flush=True)


def run_evaluate() -> None:
    tokenizer = load_gpt1_tokenizer()
    metadata = data_metadata(verify_hash=True)
    packed = packing(metadata)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    streams = {
        "bookcorpus_validation": bookcorpus_validation_stream(metadata),
        "external_wikitext_validation": external_validation_stream(tokenizer),
    }
    report: dict[str, object] = {
        "selection_metric": "bookcorpus_validation_perplexity",
        "packing": packed,
        "validation_tokens": {name: len(token_ids) for name, token_ids in streams.items()},
        "checkpoints": {},
    }
    for kind in ("best", "final"):
        path = CHECKPOINT_DIR / f"loop5_real_bookcorpus_{kind}.pt"
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model = load_checkpoint(path, device)
        metrics = {}
        for name, token_ids in streams.items():
            loader = build_pretrain_dataloader(
                token_ids, block_size=BLOCK_SIZE, batch_size=MICRO_BATCH_SIZE, shuffle=False
            )
            metrics[f"{name}_perplexity"] = evaluate_perplexity(model, loader, device)
        report["checkpoints"][kind] = {
            "path": str(path.relative_to(PROJECT_ROOT)),
            "step": checkpoint["step"],
            "model_config": checkpoint["model_config"],
            **metrics,
        }
        del model
        torch.cuda.empty_cache()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    output = REPORT_DIR / "checkpoint_evaluation.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("memory", "gate", "train", "evaluate"), required=True)
    args = parser.parse_args()
    {"memory": run_memory_probe, "gate": run_gate, "train": run_train, "evaluate": run_evaluate}[args.stage]()
