"""Phase 8: overfit TinyGPT on two English-German examples.

The point of this run is diagnostic, not generalization.  A correct training
stack should drive the target-only loss near zero and greedily reproduce both
training targets from prompts that end at ``<sep>``.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
from torch import Tensor

from reproduce_attention_is_all_you_need.src.model import TinyGPT, TinyGPTConfig
from reproduce_attention_is_all_you_need.src.training_format import (
    DecoderOnlyItem,
    build_decoder_only_item,
    load_gpt2_translation_tokenizer,
)


OVERFIT_PAIRS = (
    ("I love you.", "Ich liebe dich."),
    ("Good morning.", "Guten Morgen."),
)


@dataclass(frozen=True)
class OverfitConfig:
    block_size: int = 128
    n_layer: int = 2
    n_head: int = 2
    n_embd: int = 128
    dropout: float = 0.0
    learning_rate: float = 3e-4
    weight_decay: float = 0.0
    max_steps: int = 5000
    eval_interval: int = 100
    loss_threshold: float = 0.02
    seed: int = 7


@dataclass(frozen=True)
class GenerationResult:
    english: str
    expected: str
    generated: str
    exact_token_match: bool


@dataclass(frozen=True)
class OverfitResult:
    initial_loss: float
    final_loss: float
    steps: int
    generations: tuple[GenerationResult, ...]

    @property
    def passed(self) -> bool:
        return self.final_loss <= 0.02 and all(item.exact_token_match for item in self.generations)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_overfit_batch(
    tokenizer: Any,
    block_size: int,
    device: torch.device,
    pairs: Sequence[tuple[str, str]] = OVERFIT_PAIRS,
) -> tuple[dict[str, Tensor], tuple[DecoderOnlyItem, ...]]:
    items = tuple(
        build_decoder_only_item(english, german, tokenizer, block_size=block_size)
        for english, german in pairs
    )
    max_length = max(len(item.input_ids) for item in items)
    pad_token_id = int(tokenizer.pad_token_id)

    def padded(values: list[int], fill: int) -> list[int]:
        return values + [fill] * (max_length - len(values))

    batch = {
        "input_ids": torch.tensor(
            [padded(item.input_ids, pad_token_id) for item in items],
            dtype=torch.long,
            device=device,
        ),
        "labels": torch.tensor(
            [padded(item.labels, -100) for item in items],
            dtype=torch.long,
            device=device,
        ),
        "attention_mask": torch.tensor(
            [padded(item.attention_mask, 0) for item in items],
            dtype=torch.long,
            device=device,
        ),
    }
    return batch, items


@torch.no_grad()
def greedy_generate(
    model: TinyGPT,
    prompt_ids: Sequence[int],
    eos_token_id: int,
    max_new_tokens: int,
) -> list[int]:
    """Generate new token ids only, stopping after EOS is emitted."""
    model.eval()
    device = next(model.parameters()).device
    input_ids = torch.tensor([list(prompt_ids)], dtype=torch.long, device=device)
    generated: list[int] = []

    for _ in range(max_new_tokens):
        if input_ids.shape[1] > model.config.block_size:
            raise ValueError("generation exceeded the configured block_size")
        attention_mask = torch.ones_like(input_ids)
        next_id = int(model(input_ids, attention_mask=attention_mask).logits[0, -1].argmax())
        generated.append(next_id)
        if next_id == eos_token_id:
            break
        input_ids = torch.cat(
            [input_ids, torch.tensor([[next_id]], dtype=torch.long, device=device)], dim=1
        )

    return generated


def evaluate_memorization(
    model: TinyGPT,
    tokenizer: Any,
    items: Sequence[DecoderOnlyItem],
    pairs: Sequence[tuple[str, str]] = OVERFIT_PAIRS,
) -> tuple[GenerationResult, ...]:
    results = []
    eos_token_id = int(tokenizer.eos_token_id)
    for (english, german), item in zip(pairs, items):
        prompt_ids = item.input_ids[: item.prompt_length]
        expected_ids = item.input_ids[item.prompt_length : item.prompt_length + item.target_length]
        generated_ids = greedy_generate(
            model,
            prompt_ids,
            eos_token_id=eos_token_id,
            max_new_tokens=item.target_length + 4,
        )
        results.append(
            GenerationResult(
                english=english,
                expected=tokenizer.decode(expected_ids, skip_special_tokens=False).strip(),
                generated=tokenizer.decode(generated_ids, skip_special_tokens=False).strip(),
                exact_token_match=generated_ids == expected_ids,
            )
        )
    return tuple(results)


def train_overfit_two(
    model: TinyGPT,
    tokenizer: Any,
    config: OverfitConfig,
    device: torch.device,
) -> OverfitResult:
    batch, items = make_overfit_batch(tokenizer, config.block_size, device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )

    model.train()
    initial_loss = float(model(**batch).loss.detach())
    final_loss = initial_loss
    generations: tuple[GenerationResult, ...] = ()

    for step in range(1, config.max_steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = model(**batch).loss
        if loss is None:
            raise RuntimeError("model did not return a training loss")
        loss.backward()
        optimizer.step()
        final_loss = float(loss.detach())

        if step == 1 or step % config.eval_interval == 0 or step == config.max_steps:
            generations = evaluate_memorization(model, tokenizer, items)
            print(
                f"step={step} loss={final_loss:.6f} "
                f"exact={sum(result.exact_token_match for result in generations)}/{len(generations)}"
            )
            if final_loss <= config.loss_threshold and all(
                result.exact_token_match for result in generations
            ):
                return OverfitResult(initial_loss, final_loss, step, generations)

    return OverfitResult(initial_loss, final_loss, config.max_steps, generations)


def save_checkpoint(
    path: Path,
    model: TinyGPT,
    overfit_config: Any,
    result: Any,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_config": asdict(model.config),
            "overfit_config": asdict(overfit_config),
            "model_state_dict": model.state_dict(),
            "result": asdict(result),
        },
        path,
    )


def load_checkpoint(path: Path, device: torch.device) -> TinyGPT:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = TinyGPT(TinyGPTConfig(**checkpoint["model_config"])).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def write_report(
    path: Path,
    config: OverfitConfig,
    result: OverfitResult,
    device: torch.device,
    checkpoint_verified: bool,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Phase 8: Overfit two examples",
        "",
        "Leading word: memorization.",
        "",
        f"- Result: {'PASS' if result.passed and checkpoint_verified else 'FAIL'}",
        f"- Device: `{device}`",
        f"- Steps: {result.steps}",
        f"- Initial loss: `{result.initial_loss:.6f}`",
        f"- Final loss: `{result.final_loss:.6f}`",
        f"- Loss threshold: `{config.loss_threshold:.6f}`",
        f"- Checkpoint reload reproduces outputs: `{checkpoint_verified}`",
        "",
        "## Prompt-only greedy generations",
        "",
    ]
    for generation in result.generations:
        lines.extend(
            [
                f"- EN: {generation.english}",
                f"  - Expected: `{generation.expected}`",
                f"  - Generated: `{generation.generated}`",
                f"  - Exact token match: `{generation.exact_token_match}`",
            ]
        )
    lines.extend(["", "## Configuration", "", "```json", json.dumps(asdict(config), indent=2), "```", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer-name", default="gpt2")
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("reproduce_attention_is_all_you_need/checkpoints/checkpoint_overfit_2.pt"),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("reproduce_attention_is_all_you_need/reports/overfit_2_report.md"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    config = OverfitConfig(max_steps=args.max_steps, eval_interval=args.eval_interval)
    set_seed(config.seed)
    tokenizer = load_gpt2_translation_tokenizer(args.tokenizer_name, local_files_only=True)
    model_config = TinyGPTConfig(
        vocab_size=len(tokenizer),
        block_size=config.block_size,
        n_layer=config.n_layer,
        n_head=config.n_head,
        n_embd=config.n_embd,
        dropout=config.dropout,
    )
    model = TinyGPT(model_config).to(device)
    print(f"device={device} parameters={model.num_parameters:,} vocab_size={len(tokenizer):,}")

    result = train_overfit_two(model, tokenizer, config, device)
    save_checkpoint(args.checkpoint, model, config, result)

    _, items = make_overfit_batch(tokenizer, config.block_size, device)
    reloaded_model = load_checkpoint(args.checkpoint, device)
    reloaded_generations = evaluate_memorization(reloaded_model, tokenizer, items)
    checkpoint_verified = reloaded_generations == result.generations
    write_report(args.report, config, result, device, checkpoint_verified)

    print(f"checkpoint={args.checkpoint}")
    print(f"report={args.report}")
    for generation in result.generations:
        print(f"{generation.english} -> {generation.generated}")
    if not result.passed or not checkpoint_verified:
        raise SystemExit("Phase 8 gate failed")
    print("phase_8=PASS")


if __name__ == "__main__":
    main()
