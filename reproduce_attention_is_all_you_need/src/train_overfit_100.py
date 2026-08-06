"""Phase 9: make TinyGPT memorize 100 English-German pairs."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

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
from reproduce_attention_is_all_you_need.src.training_format import (
    DecoderOnlyItem,
    build_decoder_only_item,
    load_gpt2_translation_tokenizer,
)


FIXED_PAIRS = (
    ("I love you.", "Ich liebe dich."),
    ("Where is the train station?", "Wo ist der Bahnhof?"),
    ("This is my house.", "Das ist mein Haus."),
    ("Thank you very much.", "Vielen Dank."),
)


@dataclass(frozen=True)
class PhaseNineConfig:
    num_examples: int = 100
    block_size: int = 128
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 256
    batch_size: int = 16
    learning_rate: float = 3e-4
    dropout: float = 0.0
    weight_decay: float = 0.0
    max_steps: int = 5000
    eval_interval: int = 250
    loss_threshold: float = 0.05
    token_accuracy_threshold: float = 0.98
    exact_generation_threshold: float = 0.90
    seed: int = 7


@dataclass(frozen=True)
class PredictionSnapshot:
    step: int
    loss: float
    token_accuracy: float
    fixed_exact: int
    fixed_outputs: tuple[str, ...]


@dataclass(frozen=True)
class PhaseNineResult:
    initial_loss: float
    final_loss: float
    token_accuracy: float
    exact_generations: int
    source_copies: int
    steps: int
    generations: tuple[GenerationResult, ...]
    dynamics: tuple[PredictionSnapshot, ...]


def load_phase_nine_pairs(path: Path, num_examples: int = 100) -> tuple[tuple[str, str], ...]:
    if num_examples < len(FIXED_PAIRS):
        raise ValueError(f"num_examples must be at least {len(FIXED_PAIRS)}")
    corpus_count = num_examples - len(FIXED_PAIRS)
    corpus_pairs = tuple(
        (example.english, example.german)
        for example in read_tokenized_jsonl(path, max_examples=corpus_count)
    )
    if len(corpus_pairs) != corpus_count:
        raise ValueError(f"expected {corpus_count} corpus examples, found {len(corpus_pairs)}")
    return FIXED_PAIRS + corpus_pairs


def tokenize_pairs(
    pairs: Sequence[tuple[str, str]], tokenizer: Any, block_size: int
) -> tuple[DecoderOnlyItem, ...]:
    return tuple(
        build_decoder_only_item(english, german, tokenizer, block_size=block_size)
        for english, german in pairs
    )


def tensorize_items(
    items: Sequence[DecoderOnlyItem], pad_token_id: int
) -> dict[str, Tensor]:
    max_length = max(len(item.input_ids) for item in items)

    def padded(values: Sequence[int], fill: int) -> list[int]:
        return list(values) + [fill] * (max_length - len(values))

    return {
        "input_ids": torch.tensor(
            [padded(item.input_ids, pad_token_id) for item in items], dtype=torch.long
        ),
        "labels": torch.tensor([padded(item.labels, -100) for item in items], dtype=torch.long),
        "attention_mask": torch.tensor(
            [padded(item.attention_mask, 0) for item in items], dtype=torch.long
        ),
    }


def select_batch(tensors: dict[str, Tensor], indices: Tensor, device: torch.device) -> dict[str, Tensor]:
    return {key: value[indices].to(device) for key, value in tensors.items()}


@torch.no_grad()
def teacher_forced_metrics(
    model: TinyGPT,
    tensors: dict[str, Tensor],
    batch_size: int,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    loss_sum = 0.0
    correct = 0
    token_count = 0
    for start in range(0, tensors["input_ids"].shape[0], batch_size):
        indices = torch.arange(start, min(start + batch_size, tensors["input_ids"].shape[0]))
        batch = select_batch(tensors, indices, device)
        output = model(**batch)
        shifted_labels = batch["labels"][:, 1:]
        supervised = shifted_labels != -100
        count = int(supervised.sum())
        loss_sum += float(output.loss) * count
        predictions = output.logits[:, :-1].argmax(dim=-1)
        correct += int(((predictions == shifted_labels) & supervised).sum())
        token_count += count
    return loss_sum / token_count, correct / token_count


def phase_nine_passed(result: PhaseNineResult, config: PhaseNineConfig) -> bool:
    exact_rate = result.exact_generations / config.num_examples
    return (
        result.final_loss <= config.loss_threshold
        and result.token_accuracy >= config.token_accuracy_threshold
        and exact_rate >= config.exact_generation_threshold
        and result.source_copies == 0
    )


def train_overfit_100(
    model: TinyGPT,
    tokenizer: Any,
    pairs: Sequence[tuple[str, str]],
    items: Sequence[DecoderOnlyItem],
    tensors: dict[str, Tensor],
    config: PhaseNineConfig,
    device: torch.device,
) -> PhaseNineResult:
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    generator = torch.Generator().manual_seed(config.seed)
    permutation = torch.randperm(len(items), generator=generator)
    cursor = 0
    initial_loss, _ = teacher_forced_metrics(model, tensors, config.batch_size, device)
    dynamics: list[PredictionSnapshot] = []
    final_loss = initial_loss
    token_accuracy = 0.0

    for step in range(1, config.max_steps + 1):
        if cursor + config.batch_size > len(items):
            permutation = torch.randperm(len(items), generator=generator)
            cursor = 0
        indices = permutation[cursor : cursor + config.batch_size]
        cursor += config.batch_size
        batch = select_batch(tensors, indices, device)

        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = model(**batch).loss
        if loss is None or not torch.isfinite(loss):
            raise RuntimeError(f"invalid training loss at step {step}: {loss}")
        loss.backward()
        optimizer.step()

        should_evaluate = step == 1 or step % config.eval_interval == 0 or step == config.max_steps
        if not should_evaluate:
            continue

        final_loss, token_accuracy = teacher_forced_metrics(
            model, tensors, config.batch_size, device
        )
        fixed_generations = evaluate_memorization(
            model, tokenizer, items[: len(FIXED_PAIRS)], pairs[: len(FIXED_PAIRS)]
        )
        snapshot = PredictionSnapshot(
            step=step,
            loss=final_loss,
            token_accuracy=token_accuracy,
            fixed_exact=sum(item.exact_token_match for item in fixed_generations),
            fixed_outputs=tuple(item.generated for item in fixed_generations),
        )
        dynamics.append(snapshot)
        print(
            f"step={step} loss={final_loss:.6f} token_accuracy={token_accuracy:.4f} "
            f"fixed_exact={snapshot.fixed_exact}/{len(FIXED_PAIRS)}"
        )

        if final_loss <= config.loss_threshold and token_accuracy >= config.token_accuracy_threshold:
            generations = evaluate_memorization(model, tokenizer, items, pairs)
            exact = sum(item.exact_token_match for item in generations)
            source_copies = sum(
                item.generated.removesuffix(" <eos>").strip() == item.english.strip()
                for item in generations
            )
            print(f"full_generation exact={exact}/{len(items)} source_copies={source_copies}")
            candidate = PhaseNineResult(
                initial_loss,
                final_loss,
                token_accuracy,
                exact,
                source_copies,
                step,
                generations,
                tuple(dynamics),
            )
            if phase_nine_passed(candidate, config):
                return candidate

    generations = evaluate_memorization(model, tokenizer, items, pairs)
    exact = sum(item.exact_token_match for item in generations)
    source_copies = sum(
        item.generated.removesuffix(" <eos>").strip() == item.english.strip()
        for item in generations
    )
    return PhaseNineResult(
        initial_loss,
        final_loss,
        token_accuracy,
        exact,
        source_copies,
        config.max_steps,
        generations,
        tuple(dynamics),
    )


def write_samples(path: Path, result: PhaseNineResult) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for index, generation in enumerate(result.generations, start=1):
        lines.extend(
            [
                f"[{index}] EN: {generation.english}",
                f"    expected: {generation.expected}",
                f"    generated: {generation.generated}",
                f"    exact: {generation.exact_token_match}",
                "",
            ]
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def write_report(
    path: Path,
    config: PhaseNineConfig,
    result: PhaseNineResult,
    device: torch.device,
    checkpoint_verified: bool,
) -> None:
    exact_rate = result.exact_generations / config.num_examples
    passed = phase_nine_passed(result, config) and checkpoint_verified
    lines = [
        "# Phase 9: Overfit 100 examples",
        "",
        "Leading word: capacity.",
        "",
        f"- Result: {'PASS' if passed else 'FAIL'}",
        f"- Device: `{device}`",
        f"- Steps: {result.steps}",
        f"- Initial loss: `{result.initial_loss:.6f}`",
        f"- Final loss: `{result.final_loss:.6f}`",
        f"- Teacher-forced target-token accuracy: `{result.token_accuracy:.2%}`",
        f"- Exact prompt-only greedy generations: `{result.exact_generations}/{config.num_examples}` (`{exact_rate:.2%}`)",
        f"- Source copies: `{result.source_copies}`",
        f"- Checkpoint reload reproduces fixed outputs: `{checkpoint_verified}`",
        "",
        "## Fixed-example prediction dynamics",
        "",
        "| Step | Loss | Token accuracy | Fixed exact |",
        "| ---: | ---: | ---: | ---: |",
    ]
    lines.extend(
        f"| {snapshot.step} | {snapshot.loss:.6f} | {snapshot.token_accuracy:.2%} | {snapshot.fixed_exact}/{len(FIXED_PAIRS)} |"
        for snapshot in result.dynamics
    )
    lines.extend(["", "## Final fixed outputs", ""])
    for generation in result.generations[: len(FIXED_PAIRS)]:
        lines.extend(
            [
                f"- EN: {generation.english}",
                f"  - Expected: `{generation.expected}`",
                f"  - Generated: `{generation.generated}`",
                f"  - Exact: `{generation.exact_token_match}`",
            ]
        )
    lines.extend(
        ["", "## Configuration", "", "```json", json.dumps(asdict(config), indent=2), "```", ""]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(
            "reproduce_attention_is_all_you_need/data/processed/"
            "multi30k_train_10k.gpt2_option_b.jsonl"
        ),
    )
    parser.add_argument("--tokenizer-name", default="gpt2")
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("reproduce_attention_is_all_you_need/checkpoints/checkpoint_overfit_100.pt"),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("reproduce_attention_is_all_you_need/reports/overfit_100_report.md"),
    )
    parser.add_argument(
        "--samples",
        type=Path,
        default=Path("reproduce_attention_is_all_you_need/reports/samples_overfit_100.txt"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available() else
        "cpu" if args.device == "auto" else args.device
    )
    config = PhaseNineConfig(max_steps=args.max_steps, eval_interval=args.eval_interval)
    set_seed(config.seed)
    tokenizer = load_gpt2_translation_tokenizer(args.tokenizer_name, local_files_only=True)
    pairs = load_phase_nine_pairs(args.data, config.num_examples)
    items = tokenize_pairs(pairs, tokenizer, config.block_size)
    tensors = tensorize_items(items, int(tokenizer.pad_token_id))
    model = TinyGPT(
        TinyGPTConfig(
            vocab_size=len(tokenizer),
            block_size=config.block_size,
            n_layer=config.n_layer,
            n_head=config.n_head,
            n_embd=config.n_embd,
            dropout=config.dropout,
        )
    ).to(device)
    print(
        f"device={device} parameters={model.num_parameters:,} examples={len(items)} "
        f"sequence_length={tensors['input_ids'].shape[1]}"
    )

    result = train_overfit_100(model, tokenizer, pairs, items, tensors, config, device)
    save_checkpoint(args.checkpoint, model, config, result)
    reloaded = load_checkpoint(args.checkpoint, device)
    original_fixed = result.generations[: len(FIXED_PAIRS)]
    reloaded_fixed = evaluate_memorization(
        reloaded, tokenizer, items[: len(FIXED_PAIRS)], pairs[: len(FIXED_PAIRS)]
    )
    checkpoint_verified = reloaded_fixed == original_fixed
    write_report(args.report, config, result, device, checkpoint_verified)
    write_samples(args.samples, result)

    print(f"checkpoint={args.checkpoint}")
    print(f"report={args.report}")
    print(f"samples={args.samples}")
    if not phase_nine_passed(result, config) or not checkpoint_verified:
        raise SystemExit("Phase 9 gate failed")
    print("phase_9=PASS")


if __name__ == "__main__":
    main()
