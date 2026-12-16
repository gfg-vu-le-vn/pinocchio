"""Phase 8.5: GLUE fine-tune trainer.

Same trainer serves two roles depending on `pretrained_checkpoint_path`:
  - pretrained checkpoint given -> the actual fine-tune run (Phase 10+)
  - pretrained_checkpoint_path=None -> Phase 8.5's from-scratch baseline:
    identical architecture and head, random init instead of the pretrained
    checkpoint. Every GLUE phase's "does pretraining actually help"
    comparison is this same function called twice.

Uses the paper's fine-tuning hyperparameters (README Phase 7 table): LR
6.25e-5 when starting from a pretrained checkpoint, batch_size=32, exactly 3 epochs,
linear decay with warmup over the first 0.2% of training steps, classifier
dropout 0.1 (already in ClassifierHead), lambda=0.5 for the auxiliary LM loss
(toggle to 0.0 for Phase 18's ablation). Phase 8.8's from-scratch baseline
(pretrained_checkpoint_path=None) uses the pretraining LR, 2.5e-4, instead:
6.25e-5 is 40x smaller specifically to avoid overwriting pretrained weights,
which doesn't apply to a randomly-initialized model.

Sequences longer than the model's block_size are dropped, not truncated --
see the block_size extension decision: the Loop 1 checkpoint's block_size=128
is extended to 256 (`model.extend_block_size`) before fine-tuning, which
brings every task's drop rate under 0.1% (RTE: 298/2485 dropped at 128 vs.
2/2485 at 256) -- see the conversation's length-distribution check.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from classifier_head import ClassifierHead, gather_extract_hidden, pad_examples
from finetune_dataset import TASK_FIELDS, TASK_FORMAT, transform_row
from finetune_objective import compute_l1_aux_lm_loss, compute_l2_task_loss
from glue_filter import read_jsonl
from metrics import TASK_METRIC, compute_metric
from model import GPT, GPTConfig, extend_block_size
from scaling import LOOP_2, LOOP_4, LOOP_5
from tokenizer import SpecialTokens, load_gpt1_tokenizer
from train_pretrain import load_checkpoint

LABEL_MAPS: dict[str, dict[str, int]] = {
    "cola": {"0": 0, "1": 1},
    "sst2": {"0": 0, "1": 1},
    "mrpc": {"0": 0, "1": 1},
    "qqp": {"0": 0, "1": 1},
    "rte": {"entailment": 0, "not_entailment": 1},
    "qnli": {"entailment": 0, "not_entailment": 1},
    "mnli": {"entailment": 0, "neutral": 1, "contradiction": 2},
}
IS_REGRESSION: dict[str, bool] = {task: False for task in TASK_FORMAT}
IS_REGRESSION["stsb"] = True
NUM_LABELS: dict[str, int] = {"mnli": 3, "stsb": 1} | {t: 2 for t in TASK_FORMAT if t not in ("mnli", "stsb")}
FINETUNE_EPOCHS = 3
LABEL_FIELD: dict[str, str] = {"stsb": "score", "qqp": "is_duplicate"} | {
    t: "gold_label" if t == "mnli" else "label" for t in TASK_FORMAT if t not in ("stsb", "qqp")
}


@dataclass(frozen=True)
class FinetuneExample:
    input_ids: tuple[int, ...]
    reversed_input_ids: tuple[int, ...] | None
    label: float


def build_finetune_examples(
    task: str, split: str, repaired_dir: Path, tokenizer, tokens: SpecialTokens, max_length: int
) -> list[FinetuneExample]:
    rows = read_jsonl(repaired_dir / task / f"{split}.repaired.jsonl")
    label_field = LABEL_FIELD[task]
    label_map = LABEL_MAPS.get(task)
    is_regression = IS_REGRESSION[task]

    examples = []
    dropped = 0
    for row in rows:
        if label_field not in row:
            continue  # unlabeled test split
        transformed = transform_row(row, task, tokenizer, tokens)
        if len(transformed.input_ids) > max_length:
            dropped += 1
            continue
        label = float(row[label_field]) if is_regression else float(label_map[str(row[label_field])])
        examples.append(
            FinetuneExample(
                input_ids=transformed.input_ids,
                reversed_input_ids=transformed.reversed_input_ids,
                label=label,
            )
        )
    if dropped:
        print(f"  {task}/{split}: dropped {dropped}/{len(rows)} examples over max_length={max_length}")
    return examples


class FinetuneDataset(Dataset):
    def __init__(self, examples: list[FinetuneExample]) -> None:
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> FinetuneExample:
        return self.examples[index]


def collate_finetune_batch(batch: list[FinetuneExample], pad_token_id: int, is_regression: bool) -> dict[str, Any]:
    input_ids, attention_mask, extract_positions = pad_examples([e.input_ids for e in batch], pad_token_id)
    label_dtype = torch.float32 if is_regression else torch.long
    labels = torch.tensor([e.label for e in batch], dtype=label_dtype)

    result: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "extract_positions": extract_positions,
        "labels": labels,
    }
    if batch[0].reversed_input_ids is not None:
        rev_ids, rev_mask, rev_positions = pad_examples([e.reversed_input_ids for e in batch], pad_token_id)
        result.update({"reversed_input_ids": rev_ids, "reversed_attention_mask": rev_mask, "reversed_extract_positions": rev_positions})
    return result


def build_finetune_optimizer(model: GPT, head: ClassifierHead, lr: float, weight_decay: float) -> torch.optim.AdamW:
    decay, no_decay = [], []
    for param in list(model.parameters()) + list(head.parameters()):
        if not param.requires_grad:
            continue
        (decay if param.dim() >= 2 else no_decay).append(param)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}], lr=lr
    )


def finetune_lr_at_step(step: int, total_steps: int, max_lr: float, warmup_fraction: float = 0.002) -> float:
    """Linear warmup over the first `warmup_fraction` of training, then
    linear decay to 0 -- the paper's fine-tuning schedule (distinct from
    pretraining's cosine anneal)."""
    warmup_steps = max(1, int(total_steps * warmup_fraction))
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return max_lr * max(0.0, 1.0 - min(progress, 1.0))


def _forward_logits_and_l1(model: GPT, head: ClassifierHead, batch: dict[str, Any]) -> tuple[Tensor, Tensor]:
    """Returns (task_logits, l1_loss). For similarity tasks (reversed_input_ids
    present), runs both orderings and sums post-head logits -- valid since
    the head is linear: Wy(a) + Wy(b) == Wy(a+b) (see classifier_head.py's
    `classify` docstring). L1 is averaged across both orderings since neither
    is more "correct" than the other for a symmetric similarity pair.
    """
    hidden = model.encode(batch["input_ids"], batch["attention_mask"])
    extract_hidden = gather_extract_hidden(hidden, batch["extract_positions"])
    logits = head(extract_hidden)
    l1 = compute_l1_aux_lm_loss(model.lm_head(hidden), batch["input_ids"], batch["attention_mask"])

    if "reversed_input_ids" in batch:
        rev_hidden = model.encode(batch["reversed_input_ids"], batch["reversed_attention_mask"])
        rev_extract_hidden = gather_extract_hidden(rev_hidden, batch["reversed_extract_positions"])
        logits = logits + head(rev_extract_hidden)
        rev_l1 = compute_l1_aux_lm_loss(
            model.lm_head(rev_hidden), batch["reversed_input_ids"], batch["reversed_attention_mask"]
        )
        l1 = (l1 + rev_l1) / 2

    return logits, l1


def evaluate_task_metric(model: GPT, head: ClassifierHead, loader: DataLoader, task: str, device) -> float:
    """Real per-task metric (Phase 8.6) -- MCC for CoLA, F1 for MRPC/QQP,
    Pearson for STS-B, accuracy otherwise. Replaces the placeholder plain
    accuracy/MSE this trainer used before Phase 8.6 existed.
    """
    model.eval()
    head.eval()
    is_regression = IS_REGRESSION[task]
    predictions: list = []
    labels: list = []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            logits, _ = _forward_logits_and_l1(model, head, batch)
            if is_regression:
                predictions.extend(logits.squeeze(-1).tolist())
            else:
                predictions.extend(logits.argmax(dim=-1).tolist())
            labels.extend(batch["labels"].tolist())
    return compute_metric(task, predictions, labels)


def run_finetune(
    task: str,
    pretrained_checkpoint_path: Path | None,
    extended_block_size: int = 256,
    lr: float | None = None,
    weight_decay: float = 0.01,
    batch_size: int = 32,
    micro_batch_size: int | None = None,
    lambda_aux: float = 0.5,
    device: torch.device | None = None,
    train_repaired_dir: Path | None = None,
    from_scratch_config: GPTConfig | None = None,
    seed: int = 0,
) -> dict[str, float]:
    """Fine-tune for the paper's fixed three-epoch schedule."""
    # 6.25e-5 exists to avoid catastrophically overwriting pretrained weights
    # (40x smaller than pretraining's 2.5e-4). With no pretrained checkpoint
    # there is nothing to protect -- Phase 8.8's from-scratch baseline is
    # random-init training on the task, the same regime as pretraining, so it
    # gets the pretraining LR instead of an LR tuned for a different purpose.
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if lr is None:
        lr = 2.5e-4 if pretrained_checkpoint_path is None else 6.25e-5
    micro_batch_size = micro_batch_size or batch_size
    if not 1 <= micro_batch_size <= batch_size:
        raise ValueError(f"micro_batch_size must be in [1, batch_size], got {micro_batch_size}")
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_gpt1_tokenizer()
    tokens = SpecialTokens()
    pad_id = tokenizer.convert_tokens_to_ids(tokens.pad)
    repaired_dir = Path(__file__).resolve().parent.parent / "data" / "repaired" / "glue"

    is_regression = IS_REGRESSION[task]
    train_examples = build_finetune_examples(
        task, "train", train_repaired_dir or repaired_dir, tokenizer, tokens, extended_block_size
    )
    valid_split = "validation_matched" if task == "mnli" else "validation"
    official_valid_examples = build_finetune_examples(task, valid_split, repaired_dir, tokenizer, tokens, extended_block_size)

    collate = lambda batch: collate_finetune_batch(batch, pad_id, is_regression)  # noqa: E731
    train_loader = DataLoader(FinetuneDataset(train_examples), batch_size=batch_size, shuffle=True, collate_fn=collate)
    official_valid_loader = DataLoader(
        FinetuneDataset(official_valid_examples), batch_size=micro_batch_size, shuffle=False, collate_fn=collate
    )

    # Every task has a leakage-free validation variant. It excludes a held-out
    # row when any normalized input text appears anywhere in the task's train
    # split, so reported metrics cannot benefit from literal-text memorization.
    dedup_path = repaired_dir / task / f"{valid_split}.dedup.repaired.jsonl"
    dedup_loader = None
    if not dedup_path.exists():
        raise FileNotFoundError(
            f"{task} requires the leakage-free validation split at {dedup_path}. "
            "Run `python src/glue_filter.py --leakage-only` first."
        )
    dedup_examples = build_finetune_examples(task, f"{valid_split}.dedup", repaired_dir, tokenizer, tokens, extended_block_size)
    dedup_loader = DataLoader(
        FinetuneDataset(dedup_examples), batch_size=micro_batch_size, shuffle=False, collate_fn=collate
    )
    valid_loader = dedup_loader

    if pretrained_checkpoint_path is not None:
        model = load_checkpoint(pretrained_checkpoint_path, device)
        if model.config.block_size < extended_block_size:
            model = extend_block_size(model, extended_block_size).to(device)
    else:
        model_config = from_scratch_config or GPTConfig(
            vocab_size=len(tokenizer), block_size=extended_block_size, n_layer=4, n_head=4, n_embd=256, dropout=0.1
        )
        model = GPT(model_config).to(device)

    head = ClassifierHead(n_embd=model.config.n_embd, num_labels=NUM_LABELS[task]).to(device)
    optimizer = build_finetune_optimizer(model, head, lr, weight_decay)
    total_steps = len(train_loader) * FINETUNE_EPOCHS

    step = 0
    for epoch in range(FINETUNE_EPOCHS):
        model.train()
        head.train()
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            current_lr = finetune_lr_at_step(step, total_steps, lr)
            for group in optimizer.param_groups:
                group["lr"] = current_lr

            optimizer.zero_grad()
            full_examples = batch["labels"].shape[0]
            # L2 is a mean over examples while L1 is a mean over real target
            # tokens. Weight each microbatch by its own denominator so the
            # accumulated gradient is the same effective-batch objective as
            # batch_size=32 (apart from the unavoidable dropout-mask draw
            # layout). Sentence-order reversals contain the same token count,
            # so _forward_logits_and_l1's directional average remains exact.
            full_l1_tokens = batch["attention_mask"][:, 1:].sum().clamp_min(1)
            batch_l1 = torch.zeros((), device=device)
            batch_l2 = torch.zeros((), device=device)
            for start in range(0, full_examples, micro_batch_size):
                stop = min(start + micro_batch_size, full_examples)
                micro = {key: value[start:stop] for key, value in batch.items()}
                logits, micro_l1 = _forward_logits_and_l1(model, head, micro)
                micro_l2 = compute_l2_task_loss(logits, micro["labels"], is_regression)
                l2_weight = (stop - start) / full_examples
                l1_weight = micro["attention_mask"][:, 1:].sum() / full_l1_tokens
                (l2_weight * micro_l2 + lambda_aux * l1_weight * micro_l1).backward()
                batch_l1 += l1_weight * micro_l1.detach()
                batch_l2 += l2_weight * micro_l2.detach()
            optimizer.step()
            l1, l2 = batch_l1, batch_l2
            step += 1

        metric = evaluate_task_metric(model, head, valid_loader, task, device)
        print(f"epoch={epoch} step={step}/{total_steps} l2={l2.item():.4f} l1={l1.item():.4f} valid_{TASK_METRIC[task]}={metric:.4f}")

    final_metric = evaluate_task_metric(model, head, valid_loader, task, device)
    result = {
        "valid_metric": final_metric,
        "metric_name": TASK_METRIC[task],
        "epochs_run": FINETUNE_EPOCHS,
    }
    result["valid_metric_official"] = evaluate_task_metric(model, head, official_valid_loader, task, device)
    print(
        f"  valid_{TASK_METRIC[task]}_official={result['valid_metric_official']:.4f} "
        "(diagnostic only; may contain train/validation text overlap)"
    )
    return result


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="rte", choices=list(TASK_FORMAT))
    parser.add_argument("--checkpoint", type=Path, default=None, help="Pretrained checkpoint; omit for from-scratch baseline.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--micro-batch-size",
        type=int,
        default=None,
        help="Split each effective training batch for gradient accumulation; optimizer steps and schedule are unchanged.",
    )
    parser.add_argument("--train-repaired-dir", type=Path, default=None, help="Optional alternate repaired train-split root.")
    parser.add_argument(
        "--model-tier",
        choices=("small", "medium", "large", "real"),
        default="small",
        help="From-scratch model size.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Seed for model initialization, dropout, and data shuffling.")
    parser.add_argument(
        "--lambda-aux",
        type=float,
        default=0.5,
        help="Weight of the auxiliary LM loss (0.5 is the paper default; 0 disables it).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Defaults to 6.25e-5 with --checkpoint, 2.5e-4 without (from-scratch baseline).",
    )
    args = parser.parse_args()

    from_scratch_config = None
    if args.checkpoint is None and args.model_tier in ("medium", "large", "real"):
        loop_config = {"medium": LOOP_2, "large": LOOP_4, "real": LOOP_5}[args.model_tier]
        block_size = 512 if args.model_tier == "real" else 256
        from_scratch_config = loop_config.model_config(len(load_gpt1_tokenizer()), block_size=block_size)
    result = run_finetune(
        args.task,
        args.checkpoint,
        lr=args.lr,
        batch_size=args.batch_size,
        micro_batch_size=args.micro_batch_size,
        lambda_aux=args.lambda_aux,
        train_repaired_dir=args.train_repaired_dir,
        from_scratch_config=from_scratch_config,
        seed=args.seed,
    )
    print(result)


if __name__ == "__main__":
    main()
