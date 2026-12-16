"""Phase 9.2: zero-shot SST-2 sentiment from next-token probabilities.

For each review, append ``" very"`` and compare the model's probability of
the next token ``" positive"`` against ``" negative"``. No classifier head,
threshold calibration, or model updates are used.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.nn import functional as F

from glue_filter import read_jsonl
from metrics import accuracy
from model import extend_block_size
from tokenizer import SpecialTokens, load_gpt1_tokenizer
from train_pretrain import load_checkpoint


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "phase7_wikitext2_small_best.pt"
SST2_VALIDATION = PROJECT_ROOT / "data" / "repaired" / "glue" / "sst2" / "validation.dedup.repaired.jsonl"
REPORT_PATH = PROJECT_ROOT / "reports" / "phase_09_2_sst2_zero_shot.md"


def next_token_log_probability(model, prompt_ids: list[int], candidate_id: int, device: torch.device) -> float:
    """Return log P(candidate token | prompt)."""
    input_ids = torch.tensor([prompt_ids], device=device)
    with torch.inference_mode():
        next_logits = model(input_ids).logits[0, -1]
    return F.log_softmax(next_logits, dim=-1)[candidate_id].item()


def run(checkpoint: Path = DEFAULT_CHECKPOINT, output_path: Path = REPORT_PATH) -> dict[str, float | int]:
    if not SST2_VALIDATION.is_file():
        raise FileNotFoundError(f"Missing leakage-free SST-2 validation split: {SST2_VALIDATION}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_gpt1_tokenizer()
    tokens = SpecialTokens()
    bos_id = tokenizer.convert_tokens_to_ids(tokens.bos)
    very_ids = tokenizer.encode(" very")
    positive_ids = tokenizer.encode(" positive")
    negative_ids = tokenizer.encode(" negative")
    if len(positive_ids) != 1 or len(negative_ids) != 1:
        raise ValueError("Phase 9.2 requires positive and negative to be single-token continuations")

    model = extend_block_size(load_checkpoint(checkpoint, device), 256).to(device).eval()
    rows = read_jsonl(SST2_VALIDATION)
    predictions, labels = [], []
    positive_wins = 0
    for row in rows:
        prompt_ids = [bos_id, *tokenizer.encode(row["sentence"]), *very_ids]
        if len(prompt_ids) > model.config.block_size:
            raise ValueError(f"SST-2 prompt exceeds model context: {len(prompt_ids)} tokens")
        positive = next_token_log_probability(model, prompt_ids, positive_ids[0], device)
        negative = next_token_log_probability(model, prompt_ids, negative_ids[0], device)
        prediction = int(positive > negative)  # label 1 is positive in SST-2
        positive_wins += prediction
        predictions.append(prediction)
        labels.append(int(row["label"]))

    result: dict[str, float | int] = {
        "examples": len(rows),
        "accuracy": accuracy(predictions, labels),
        "positive_predictions": positive_wins,
        "positive_labels": sum(labels),
        "positive_token_id": positive_ids[0],
        "negative_token_id": negative_ids[0],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "# Phase 9.2: SST-2-Style Zero-Shot Sentiment\n\n"
        f"Checkpoint: `{checkpoint.name}`. Validation: strict leakage-free SST-2 ({len(rows):,} examples).\n\n"
        "Prompt: `<bos> review very`; predict positive when `P( positive | prompt) > P( negative | prompt)`. "
        "No classifier head, threshold calibration, or model updates.\n\n"
        f"- Zero-shot accuracy: `{result['accuracy']:.4f}`\n"
        f"- Predicted positive: `{positive_wins:,}/{len(rows):,}`\n"
        f"- Gold positive: `{sum(labels):,}/{len(rows):,}`\n"
        f"- Token IDs: positive `{positive_ids[0]}`, negative `{negative_ids[0]}`\n",
        encoding="utf-8",
    )
    return result


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path, default=REPORT_PATH)
    args = parser.parse_args()
    print(json.dumps(run(args.checkpoint, args.output), indent=2))


if __name__ == "__main__":
    main()
