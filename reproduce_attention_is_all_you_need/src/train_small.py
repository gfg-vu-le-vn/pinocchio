"""Train TinyGPT at small, medium, or large scale on a fixed split."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Sequence, TypeVar

import torch
from torch import Tensor

from reproduce_attention_is_all_you_need.src.dataset import read_tokenized_jsonl
from reproduce_attention_is_all_you_need.src.model import TinyGPT, TinyGPTConfig
from reproduce_attention_is_all_you_need.src.train import (
    GenerationResult,
    evaluate_memorization,
    load_checkpoint,
    save_checkpoint,
    set_seed,
)
from reproduce_attention_is_all_you_need.src.train_overfit_100 import tensorize_items
from reproduce_attention_is_all_you_need.src.training_format import (
    DecoderOnlyItem,
    load_gpt2_translation_tokenizer,
)


T = TypeVar("T")


MODEL_PRESETS = {
    "small": {"n_layer": 4, "n_head": 4, "n_embd": 256},
    # Keep every attention head 64-dimensional as the model grows.
    "medium": {"n_layer": 6, "n_head": 6, "n_embd": 384},
    "large": {"n_layer": 8, "n_head": 8, "n_embd": 512},
    "elarge": {"n_layer": 8, "n_head": 16, "n_embd": 1024},
    "xlarge": {"n_layer": 12, "n_head": 16, "n_embd": 1024},
}

PRESET_DATASETS = {
    # Every Phase 14 model sees the same corpus, so differences in held-out
    # metrics can be attributed to model scale rather than data scale.
    "small": (
        Path("reproduce_attention_is_all_you_need/data/processed/"
             "tatoeba_train_100k.gpt2_option_b.jsonl"),
        99_905,
    ),
    "medium": (
        Path("reproduce_attention_is_all_you_need/data/processed/"
             "tatoeba_train_100k.gpt2_option_b.jsonl"),
        99_905,
    ),
    "large": (
        Path("reproduce_attention_is_all_you_need/data/processed/"
             "tatoeba_train_100k.gpt2_option_b.jsonl"),
        99_905,
    ),
    "elarge": (
        Path("reproduce_attention_is_all_you_need/data/processed/"
             "tatoeba_train_100k.gpt2_option_b.jsonl"),
        99_905,
    ),
    "xlarge": (
        Path("reproduce_attention_is_all_you_need/data/processed/"
             "tatoeba_train_100k.gpt2_option_b.jsonl"),
        99_905,
    ),
}


@dataclass(frozen=True)
class SmallRunConfig:
    num_examples: int = 10_000
    train_fraction: float = 0.90
    valid_fraction: float = 0.05
    block_size: int = 128
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 256
    dropout: float = 0.1
    batch_size: int = 32
    eval_batch_size: int = 32
    learning_rate: float = 3e-4
    warmup_steps: int = 500
    min_learning_rate_ratio: float = 0.10
    weight_decay: float = 0.1
    max_steps: int = 10_000
    eval_interval: int = 500
    early_stopping_patience: int = 4
    gradient_clip: float = 1.0
    sample_count: int = 30
    seed: int = 7


@dataclass(frozen=True)
class DataSplit:
    train: tuple[int, ...]
    valid: tuple[int, ...]
    test: tuple[int, ...]


@dataclass(frozen=True)
class SmallRunSnapshot:
    step: int
    train_loss: float
    valid_loss: float
    valid_token_accuracy: float
    learning_rate: float


@dataclass(frozen=True)
class SmallRunResult:
    initial_valid_loss: float
    best_step: int
    best_valid_loss: float
    best_valid_token_accuracy: float
    test_loss: float
    test_token_accuracy: float
    snapshots: tuple[SmallRunSnapshot, ...]
    generations: tuple[GenerationResult, ...]


def with_model_preset(config: SmallRunConfig, preset: str) -> SmallRunConfig:
    """Return a training config with one of the documented model scales."""
    try:
        return replace(config, **MODEL_PRESETS[preset])
    except KeyError as error:
        choices = ", ".join(sorted(MODEL_PRESETS))
        raise ValueError(f"unknown model preset {preset!r}; choose one of: {choices}") from error


def deterministic_split(
    num_examples: int,
    train_fraction: float = 0.90,
    valid_fraction: float = 0.05,
    seed: int = 7,
) -> DataSplit:
    if num_examples <= 0:
        raise ValueError("num_examples must be positive")
    if not 0.0 < train_fraction < 1.0 or not 0.0 < valid_fraction < 1.0:
        raise ValueError("split fractions must be between zero and one")
    if train_fraction + valid_fraction >= 1.0:
        raise ValueError("train_fraction + valid_fraction must be less than one")

    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(num_examples, generator=generator).tolist()
    train_end = int(num_examples * train_fraction)
    valid_end = train_end + int(num_examples * valid_fraction)
    return DataSplit(
        train=tuple(indices[:train_end]),
        valid=tuple(indices[train_end:valid_end]),
        test=tuple(indices[valid_end:]),
    )


def load_small_run_data(
    path: Path, num_examples: int
) -> tuple[tuple[tuple[str, str], ...], tuple[DecoderOnlyItem, ...]]:
    examples = tuple(read_tokenized_jsonl(path, max_examples=num_examples))
    if len(examples) != num_examples:
        raise ValueError(f"expected {num_examples} examples, found {len(examples)}")

    pairs = tuple((example.english, example.german) for example in examples)
    items = tuple(
        DecoderOnlyItem(
            input_ids=list(example.input_ids[: example.real_length]),
            labels=list(example.labels[: example.real_length]),
            attention_mask=list(example.attention_mask[: example.real_length]),
            prompt_length=example.prompt_length,
            target_length=example.target_length,
            text=example.text,
            label_policy=example.label_policy,
        )
        for example in examples
    )
    return pairs, items


def select_batch(tensors: dict[str, Tensor], indices: Sequence[int], device: torch.device) -> dict[str, Tensor]:
    index_tensor = torch.as_tensor(indices, dtype=torch.long)
    return {key: value[index_tensor].to(device, non_blocking=True) for key, value in tensors.items()}


@torch.no_grad()
def evaluate_split(
    model: TinyGPT,
    tensors: dict[str, Tensor],
    indices: Sequence[int],
    batch_size: int,
    device: torch.device,
    use_amp: bool,
) -> tuple[float, float]:
    model.eval()
    loss_sum = 0.0
    correct = 0
    token_count = 0
    for start in range(0, len(indices), batch_size):
        batch = select_batch(tensors, indices[start : start + batch_size], device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            output = model(**batch)
        shifted_labels = batch["labels"][:, 1:]
        supervised = shifted_labels != -100
        count = int(supervised.sum())
        loss_sum += float(output.loss) * count
        predictions = output.logits[:, :-1].argmax(dim=-1)
        correct += int(((predictions == shifted_labels) & supervised).sum())
        token_count += count
    return loss_sum / token_count, correct / token_count


def cosine_learning_rate(step: int, config: SmallRunConfig) -> float:
    """Warm up, then cosine-decay to a nonzero learning-rate floor."""
    if not 0 <= step <= config.max_steps:
        raise ValueError("step must be between zero and max_steps")
    if config.warmup_steps < 0 or config.warmup_steps >= config.max_steps:
        raise ValueError("warmup_steps must be nonnegative and below max_steps")
    if not 0.0 <= config.min_learning_rate_ratio <= 1.0:
        raise ValueError("min_learning_rate_ratio must be between zero and one")
    if step < config.warmup_steps:
        return config.learning_rate * (step + 1) / config.warmup_steps
    progress = (step - config.warmup_steps) / (config.max_steps - config.warmup_steps)
    multiplier = config.min_learning_rate_ratio + (1.0 - config.min_learning_rate_ratio) * (
        1.0 + math.cos(math.pi * progress)
    ) / 2.0
    return config.learning_rate * multiplier


def train_small_run(
    model: TinyGPT,
    tensors: dict[str, Tensor],
    split: DataSplit,
    config: SmallRunConfig,
    device: torch.device,
    checkpoint_path: Path,
    start_step: int = 0,
) -> tuple[float, int, float, float, tuple[SmallRunSnapshot, ...]]:
    if not 0 <= start_step < config.max_steps:
        raise ValueError("start_step must be nonnegative and below max_steps")
    use_amp = device.type == "cuda"
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    generator = torch.Generator().manual_seed(config.seed + 1)
    permutation = torch.tensor(split.train)[
        torch.randperm(len(split.train), generator=generator)
    ]
    cursor = 0
    interval_loss_sum = 0.0
    interval_steps = 0
    snapshots: list[SmallRunSnapshot] = []

    initial_valid_loss, initial_valid_accuracy = evaluate_split(
        model, tensors, split.valid, config.eval_batch_size, device, use_amp
    )
    best_valid_loss = initial_valid_loss
    best_valid_accuracy = initial_valid_accuracy
    best_step = start_step
    evaluations_without_improvement = 0

    # Historical checkpoints saved model weights but not optimizer moments.
    # Preserve their validation score as the continuation baseline, then use a
    # fresh optimizer with a deliberately conservative continuation schedule.
    if start_step:
        baseline = SmallRunSnapshot(
            start_step,
            math.nan,
            initial_valid_loss,
            initial_valid_accuracy,
            cosine_learning_rate(start_step - 1, config),
        )
        save_checkpoint(checkpoint_path, model, config, baseline)

    for step in range(start_step + 1, config.max_steps + 1):
        learning_rate = cosine_learning_rate(step - 1, config)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        if cursor + config.batch_size > len(permutation):
            permutation = torch.tensor(split.train)[
                torch.randperm(len(split.train), generator=generator)
            ]
            cursor = 0
        indices = permutation[cursor : cursor + config.batch_size]
        cursor += config.batch_size
        batch = select_batch(tensors, indices, device)

        model.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            loss = model(**batch).loss
        if loss is None or not torch.isfinite(loss):
            raise RuntimeError(f"invalid training loss at step {step}: {loss}")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
        scaler.step(optimizer)
        scaler.update()
        interval_loss_sum += float(loss.detach())
        interval_steps += 1

        if step % config.eval_interval != 0 and step != config.max_steps:
            continue

        valid_loss, valid_accuracy = evaluate_split(
            model, tensors, split.valid, config.eval_batch_size, device, use_amp
        )
        train_loss = interval_loss_sum / interval_steps
        snapshot = SmallRunSnapshot(step, train_loss, valid_loss, valid_accuracy, learning_rate)
        snapshots.append(snapshot)
        print(
            f"step={step} train_loss={train_loss:.6f} valid_loss={valid_loss:.6f} "
            f"valid_token_accuracy={valid_accuracy:.4f} lr={learning_rate:.2e}"
        )
        interval_loss_sum = 0.0
        interval_steps = 0

        if valid_loss < best_valid_loss:
            best_valid_loss = valid_loss
            best_valid_accuracy = valid_accuracy
            best_step = step
            save_checkpoint(checkpoint_path, model, config, snapshot)
            print(f"best_checkpoint step={step} valid_loss={valid_loss:.6f}")
            evaluations_without_improvement = 0
        else:
            evaluations_without_improvement += 1
            if evaluations_without_improvement >= config.early_stopping_patience:
                print(
                    f"early_stop step={step} best_step={best_step} "
                    f"patience={config.early_stopping_patience}"
                )
                break

    return (
        initial_valid_loss,
        best_step,
        best_valid_loss,
        best_valid_accuracy,
        tuple(snapshots),
    )


def select_examples(values: Sequence[T], indices: Sequence[int]) -> tuple[T, ...]:
    return tuple(values[index] for index in indices)


def write_samples(path: Path, generations: Sequence[GenerationResult]) -> None:
    lines = []
    for index, generation in enumerate(generations, start=1):
        lines.extend(
            [
                f"[{index}] EN: {generation.english}",
                f"    reference: {generation.expected}",
                f"    generated: {generation.generated}",
                "",
            ]
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def write_report(
    path: Path,
    config: SmallRunConfig,
    split: DataSplit,
    result: SmallRunResult,
    device: torch.device,
    title: str,
) -> None:
    stopped_early = result.snapshots[-1].step < config.max_steps
    lines = [
        f"# {title}",
        "",
        "Leading word: generalization.",
        "",
        "- Result: COMPLETE",
        f"- Device: `{device}`",
        f"- Split: `{len(split.train)}/{len(split.valid)}/{len(split.test)}`",
        f"- Initial validation loss: `{result.initial_valid_loss:.6f}`",
        f"- Best validation loss: `{result.best_valid_loss:.6f}` at step `{result.best_step}`",
        (
            f"- Early stopping at step `{result.snapshots[-1].step}` after "
            f"`{config.early_stopping_patience}` non-improving evaluations"
            if stopped_early
            else f"- Training reached the configured maximum of `{config.max_steps}` steps"
        ),
        f"- Best validation perplexity: `{math.exp(result.best_valid_loss):.3f}`",
        f"- Best validation token accuracy: `{result.best_valid_token_accuracy:.2%}`",
        f"- Held-out test loss: `{result.test_loss:.6f}`",
        f"- Held-out test perplexity: `{math.exp(result.test_loss):.3f}`",
        f"- Held-out test token accuracy: `{result.test_token_accuracy:.2%}`",
        "",
        "## Learning curve",
        "",
        "| Step | Interval train loss | Validation loss | Validation token accuracy | Learning rate |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    lines.extend(
        f"| {snapshot.step} | {snapshot.train_loss:.6f} | {snapshot.valid_loss:.6f} | {snapshot.valid_token_accuracy:.2%} | {snapshot.learning_rate:.2e} |"
        for snapshot in result.snapshots
    )
    lines.extend(["", "## Fixed held-out samples", ""])
    for generation in result.generations:
        lines.extend(
            [
                f"- EN: {generation.english}",
                f"  - Reference: `{generation.expected}`",
                f"  - Generated: `{generation.generated}`",
            ]
        )
    lines.extend(
        ["", "## Configuration", "", "```json", json.dumps(asdict(config), indent=2), "```", ""]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--num-examples", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=10_000)
    parser.add_argument("--eval-interval", type=int, default=500)
    parser.add_argument("--model-size", choices=tuple(MODEL_PRESETS), default="small")
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--min-learning-rate-ratio", type=float, default=0.10)
    parser.add_argument("--early-stopping-patience", type=int, default=4)
    parser.add_argument("--resume-checkpoint", type=Path)
    parser.add_argument(
        "--resume-step",
        type=int,
        default=0,
        help="Global step represented by --resume-checkpoint; zero starts from random initialization.",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--samples",
        type=Path,
        default=None,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.resume_step and not args.resume_checkpoint:
        raise ValueError("--resume-step requires --resume-checkpoint")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available() else
        "cpu" if args.device == "auto" else args.device
    )
    preset_data, preset_num_examples = PRESET_DATASETS[args.model_size]
    if args.data is None:
        args.data = preset_data
    config = SmallRunConfig(
        num_examples=args.num_examples or preset_num_examples,
        max_steps=args.max_steps,
        eval_interval=args.eval_interval,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        min_learning_rate_ratio=args.min_learning_rate_ratio,
        early_stopping_patience=args.early_stopping_patience,
    )
    config = with_model_preset(config, args.model_size)
    run_name = f"phase_14_{args.model_size}"
    if args.resume_checkpoint:
        run_name += f"_{args.max_steps // 1000}k"
    if args.checkpoint is None:
        args.checkpoint = Path(
            "reproduce_attention_is_all_you_need/checkpoints/"
            f"checkpoint_{run_name}.pt"
        )
    if args.report is None:
        args.report = Path(
            "reproduce_attention_is_all_you_need/reports/"
            f"{run_name}.md"
        )
    if args.samples is None:
        args.samples = Path(
            "reproduce_attention_is_all_you_need/reports/"
            f"samples_{run_name}.txt"
        )
    set_seed(config.seed)
    tokenizer = load_gpt2_translation_tokenizer("gpt2", local_files_only=True)
    pairs, items = load_small_run_data(args.data, config.num_examples)
    tensors = tensorize_items(items, int(tokenizer.pad_token_id))
    split = deterministic_split(
        config.num_examples, config.train_fraction, config.valid_fraction, config.seed
    )
    expected_model_config = TinyGPTConfig(
        vocab_size=len(tokenizer),
        block_size=config.block_size,
        n_layer=config.n_layer,
        n_head=config.n_head,
        n_embd=config.n_embd,
        dropout=config.dropout,
    )
    if args.resume_checkpoint:
        model = load_checkpoint(args.resume_checkpoint, device)
        if model.config != expected_model_config:
            raise ValueError(
                "resume checkpoint architecture does not match the selected model-size configuration"
            )
    else:
        model = TinyGPT(expected_model_config).to(device)
    print(
        f"device={device} parameters={model.num_parameters:,} "
        f"split={len(split.train)}/{len(split.valid)}/{len(split.test)} "
        f"sequence_length={tensors['input_ids'].shape[1]} amp={device.type == 'cuda'}"
    )

    initial_loss, best_step, best_loss, best_accuracy, snapshots = train_small_run(
        model, tensors, split, config, device, args.checkpoint, start_step=args.resume_step
    )
    best_model = load_checkpoint(args.checkpoint, device)
    test_loss, test_accuracy = evaluate_split(
        best_model,
        tensors,
        split.test,
        config.eval_batch_size,
        device,
        device.type == "cuda",
    )
    sample_indices = split.valid[: config.sample_count]
    sample_items = select_examples(items, sample_indices)
    sample_pairs = select_examples(pairs, sample_indices)
    generations = evaluate_memorization(best_model, tokenizer, sample_items, sample_pairs)
    result = SmallRunResult(
        initial_loss,
        best_step,
        best_loss,
        best_accuracy,
        test_loss,
        test_accuracy,
        snapshots,
        generations,
    )
    write_report(
        args.report,
        config,
        split,
        result,
        device,
        title=(
            f"Phase 14: {args.model_size.capitalize()} model "
            f"({args.max_steps // 1000}k continuation)"
            if args.resume_checkpoint
            else f"Phase 14: {args.model_size.capitalize()} model"
        ),
    )
    write_samples(args.samples, generations)
    print(f"checkpoint={args.checkpoint}")
    print(f"report={args.report}")
    print(f"samples={args.samples}")
    print("phase_10=COMPLETE")


if __name__ == "__main__":
    main()
