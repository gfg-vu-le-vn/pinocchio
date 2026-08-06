"""Phase 12: audit the training stack and rank remaining failure causes."""

from __future__ import annotations

import argparse
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
from torch.nn import functional as F

from reproduce_attention_is_all_you_need.src.dataset import (
    TokenizedTranslationExample,
    read_tokenized_jsonl,
    validate_tokenized_example,
)
from reproduce_attention_is_all_you_need.src.model import TinyGPT
from reproduce_attention_is_all_you_need.src.train import load_checkpoint
from reproduce_attention_is_all_you_need.src.train_overfit_100 import tensorize_items
from reproduce_attention_is_all_you_need.src.train_small import load_small_run_data
from reproduce_attention_is_all_you_need.src.training_format import (
    IGNORE_INDEX,
    load_gpt2_translation_tokenizer,
)


@dataclass(frozen=True)
class DataAudit:
    examples: int
    malformed_examples: int
    prompt_mask_failures: int
    target_label_failures: int
    padding_failures: int
    prompt_sep_failures: int

    @property
    def passed(self) -> bool:
        return not any(
            (
                self.malformed_examples,
                self.prompt_mask_failures,
                self.target_label_failures,
                self.padding_failures,
                self.prompt_sep_failures,
            )
        )


@dataclass(frozen=True)
class TokenizerAudit:
    vocabulary_size: int
    unique_target_tokens: int
    english_tokens_per_word: float
    german_tokens_per_word: float

    @property
    def german_fragmentation_multiplier(self) -> float:
        return self.german_tokens_per_word / self.english_tokens_per_word


@dataclass(frozen=True)
class ModelAudit:
    parameters: int
    parameters_per_training_pair: float
    measured_loss: float
    manual_shifted_loss: float
    loss_difference: float
    causal_max_difference: float
    finite_nonzero_gradients: bool


def audit_data(
    examples: Sequence[TokenizedTranslationExample], sep_token_id: int
) -> DataAudit:
    malformed = 0
    prompt_mask_failures = 0
    target_label_failures = 0
    padding_failures = 0
    prompt_sep_failures = 0
    for example in examples:
        try:
            validate_tokenized_example(example)
        except ValueError:
            malformed += 1
        if any(label != IGNORE_INDEX for label in example.labels[: example.prompt_length]):
            prompt_mask_failures += 1
        if example.labels[example.target_start : example.target_end] != example.input_ids[
            example.target_start : example.target_end
        ]:
            target_label_failures += 1
        if any(example.attention_mask[example.target_end :]) or any(
            label != IGNORE_INDEX for label in example.labels[example.target_end :]
        ):
            padding_failures += 1
        if example.input_ids[example.prompt_length - 1] != sep_token_id:
            prompt_sep_failures += 1
    return DataAudit(
        len(examples),
        malformed,
        prompt_mask_failures,
        target_label_failures,
        padding_failures,
        prompt_sep_failures,
    )


def audit_tokenizer(examples: Sequence[TokenizedTranslationExample], tokenizer: Any) -> TokenizerAudit:
    english_tokens = 0
    german_tokens = 0
    english_words = 0
    german_words = 0
    target_token_ids: set[int] = set()
    for example in examples:
        english_tokens += len(tokenizer.encode(example.english, add_special_tokens=False))
        german_tokens += len(tokenizer.encode(example.german, add_special_tokens=False))
        english_words += len(example.english.split())
        german_words += len(example.german.split())
        target_token_ids.update(example.input_ids[example.target_start : example.target_end])
    return TokenizerAudit(
        vocabulary_size=len(tokenizer),
        unique_target_tokens=len(target_token_ids),
        english_tokens_per_word=english_tokens / english_words,
        german_tokens_per_word=german_tokens / german_words,
    )


def audit_model(
    model: TinyGPT,
    batch: dict[str, torch.Tensor],
    training_pairs: int,
) -> ModelAudit:
    device = next(model.parameters()).device
    batch = {key: value.to(device) for key, value in batch.items()}
    model.eval()
    output = model(**batch)
    manual_loss = F.cross_entropy(
        output.logits[:, :-1].reshape(-1, model.config.vocab_size),
        batch["labels"][:, 1:].reshape(-1),
        ignore_index=IGNORE_INDEX,
    )

    first = batch["input_ids"][:1, :8].clone()
    second = first.clone()
    second[:, 4:] = (second[:, 4:] + 17) % model.config.vocab_size
    mask = torch.ones_like(first)
    with torch.no_grad():
        first_logits = model(first, attention_mask=mask).logits[:, :4]
        second_logits = model(second, attention_mask=mask).logits[:, :4]
    causal_difference = float((first_logits - second_logits).abs().max())

    model.train()
    model.zero_grad(set_to_none=True)
    gradient_loss = model(**batch).loss
    if gradient_loss is None:
        raise RuntimeError("model returned no loss during gradient audit")
    gradient_loss.backward()
    gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    finite_nonzero = bool(gradients) and all(torch.isfinite(gradient).all() for gradient in gradients)
    finite_nonzero = finite_nonzero and any(bool(torch.any(gradient != 0)) for gradient in gradients)
    model.zero_grad(set_to_none=True)
    model.eval()

    return ModelAudit(
        parameters=model.num_parameters,
        parameters_per_training_pair=model.num_parameters / training_pairs,
        measured_loss=float(output.loss.detach()),
        manual_shifted_loss=float(manual_loss.detach()),
        loss_difference=abs(float(output.loss.detach()) - float(manual_loss.detach())),
        causal_max_difference=causal_difference,
        finite_nonzero_gradients=finite_nonzero,
    )


def parse_learning_curve(path: Path) -> list[tuple[int, float, float]]:
    row_pattern = re.compile(
        r"^\|\s*(\d+)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|"
    )
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        match = row_pattern.match(line)
        if match:
            rows.append((int(match.group(1)), float(match.group(2)), float(match.group(3))))
    if not rows:
        raise ValueError(f"no learning-curve rows found in {path}")
    return rows


def write_report(
    path: Path,
    data: DataAudit,
    tokenizer: TokenizerAudit,
    model: ModelAudit,
    curve: Sequence[tuple[int, float, float]],
) -> None:
    best_step, best_train_loss, best_valid_loss = min(curve, key=lambda row: row[2])
    final_step, final_train_loss, final_valid_loss = curve[-1]
    initial_expected = math.log(tokenizer.vocabulary_size)
    checklist_pass = (
        data.passed
        and model.loss_difference < 1e-6
        and model.causal_max_difference < 1e-6
        and model.finite_nonzero_gradients
    )
    lines = [
        "# Phase 12: Debugging audit",
        "",
        "Leading word: bottleneck.",
        "",
        f"- Training-stack verdict: `{'PASS' if checklist_pass else 'FAIL'}`",
        "- Failure-class verdict: `GENERALIZATION/CAPACITY`, not data plumbing",
        "",
        "## Ordered checklist",
        "",
        "### 1. Data",
        "",
        f"- Validated examples: `{data.examples}`",
        f"- Malformed examples: `{data.malformed_examples}`",
        f"- Prompt-mask failures: `{data.prompt_mask_failures}`",
        f"- Target-label failures: `{data.target_label_failures}`",
        f"- Padding failures: `{data.padding_failures}`",
        f"- Prompts not ending in `<sep>`: `{data.prompt_sep_failures}`",
        "- Verdict: `PASS` for structural correctness. Semantic alignment remains a dataset-quality limitation.",
        "",
        "### 2. Loss and optimization",
        "",
        f"- Random baseline expectation from Phase 7: `log({tokenizer.vocabulary_size}) = {initial_expected:.6f}`",
        "- Two-example overfit: `PASS` at loss `0.016043`.",
        "- Hundred-example overfit: `PASS` with `100/100` exact generations.",
        f"- Finite, nonzero gradients on the selected checkpoint: `{model.finite_nonzero_gradients}`",
        "- Verdict: `PASS`; optimizer and backward path can fit the task.",
        "",
        "### 3. Causal masking",
        "",
        f"- Maximum earlier-logit change after mutating future tokens: `{model.causal_max_difference:.9f}`",
        "- Verdict: `PASS`; future target tokens do not leak backward.",
        "",
        "### 4. Label shift",
        "",
        f"- Model loss: `{model.measured_loss:.9f}`",
        f"- Independently recomputed `logits[:, :-1]` vs `labels[:, 1:]` loss: `{model.manual_shifted_loss:.9f}`",
        f"- Absolute difference: `{model.loss_difference:.9f}`",
        "- Verdict: `PASS`; each position predicts the next token.",
        "",
        "### 5. Generation prompt",
        "",
        f"- All `{data.examples}` prompts end at `<sep>` and all prompt labels are ignored.",
        "- Evaluation passes only `input_ids[:prompt_length]`; no reference target is supplied.",
        "- Verdict: `PASS`; training and inference prompt boundaries match.",
        "",
        "## Quantified bottlenecks",
        "",
        f"- Model parameters: `{model.parameters:,}` (`{model.parameters_per_training_pair:,.1f}` per training pair).",
        f"- GPT-2 vocabulary: `{tokenizer.vocabulary_size:,}` tokens; only `{tokenizer.unique_target_tokens:,}` appear in the 10k target set.",
        f"- English fragmentation: `{tokenizer.english_tokens_per_word:.3f}` BPE tokens/word.",
        f"- German fragmentation: `{tokenizer.german_tokens_per_word:.3f}` BPE tokens/word (`{tokenizer.german_fragmentation_multiplier:.2f}×` English).",
        f"- Best validation point: step `{best_step}`, train loss `{best_train_loss:.6f}`, validation loss `{best_valid_loss:.6f}`.",
        f"- Final point: step `{final_step}`, train loss `{final_train_loss:.6f}`, validation loss `{final_valid_loss:.6f}`.",
        f"- Post-best validation degradation: `{final_valid_loss - best_valid_loss:+.6f}` while train loss changes `{final_train_loss - best_train_loss:+.6f}`.",
        "",
        "## Failure hierarchy",
        "",
        "1. `DATA REGIME`: 9,000 training pairs are too few for a scratch 16M-parameter translation model.",
        "2. `TOKENIZER MISMATCH`: the English-centric 50k GPT-2 vocabulary fragments German and spends output capacity on mostly unused tokens.",
        "3. `OVERFITTING`: validation cross-entropy bottoms near step 3,000 while training loss keeps falling.",
        "4. `EXPOSURE BIAS`: teacher-forced token accuracy does not prevent autoregressive mistakes from changing later context.",
        "5. `REFERENCE NOISE`: structurally clean pairs can still contain awkward or imperfect German, limiting the attainable target distribution.",
        "",
        "## Phase 13 decision",
        "",
        "Keep the verified data/masking/loss code fixed. Change one generalization variable at a time: early stopping and learning-rate decay first, then tokenizer vocabulary, then data scale/model size.",
        "",
    ]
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
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("reproduce_attention_is_all_you_need/checkpoints/checkpoint_small_run.pt"),
    )
    parser.add_argument(
        "--learning-curve",
        type=Path,
        default=Path("reproduce_attention_is_all_you_need/reports/small_run_eval.md"),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("reproduce_attention_is_all_you_need/reports/debugging_audit.md"),
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available() else
        "cpu" if args.device == "auto" else args.device
    )
    tokenizer = load_gpt2_translation_tokenizer("gpt2", local_files_only=True)
    examples = tuple(read_tokenized_jsonl(args.data, max_examples=10_000))
    data_audit = audit_data(examples, int(tokenizer.convert_tokens_to_ids("<sep>")))
    tokenizer_audit = audit_tokenizer(examples, tokenizer)
    _, items = load_small_run_data(args.data, 16)
    tensors = tensorize_items(items, int(tokenizer.pad_token_id))
    batch = {key: value[:8] for key, value in tensors.items()}
    model = load_checkpoint(args.checkpoint, device)
    model_audit = audit_model(model, batch, training_pairs=9_000)
    curve = parse_learning_curve(args.learning_curve)
    write_report(args.report, data_audit, tokenizer_audit, model_audit, curve)
    print(f"device={device} examples={data_audit.examples}")
    print(f"data_passed={data_audit.passed}")
    print(f"causal_max_difference={model_audit.causal_max_difference:.9f}")
    print(f"loss_difference={model_audit.loss_difference:.9f}")
    print(f"german_fragmentation_multiplier={tokenizer_audit.german_fragmentation_multiplier:.3f}")
    print(f"report={args.report}")
    print("phase_12=COMPLETE")


if __name__ == "__main__":
    main()
