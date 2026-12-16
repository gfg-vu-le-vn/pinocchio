"""Phase 9.1: zero-shot CoLA grammaticality from language-model likelihood.

The model assigns each sentence its mean next-token log-probability. A higher
score predicts grammaticality. We select one threshold on the leakage-free
CoLA validation split to maximize MCC, without adding a classifier head or
performing parameter updates. GLUE test labels are withheld, so this
calibration result is the reportable Phase 9.1 measurement.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.nn import functional as F

from glue_filter import read_jsonl
from metrics import matthews_corrcoef
from model import extend_block_size
from tokenizer import SpecialTokens, load_gpt1_tokenizer
from train_pretrain import load_checkpoint


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "phase7_wikitext2_small_best.pt"
COLA_VALIDATION = PROJECT_ROOT / "data" / "repaired" / "glue" / "cola" / "validation.dedup.repaired.jsonl"
REPORT_PATH = PROJECT_ROOT / "reports" / "phase_09_1_cola_zero_shot.md"


@dataclass(frozen=True)
class ThresholdResult:
    threshold: float
    mcc: float
    predictions: list[int]


def select_mcc_threshold(scores: list[float], labels: list[int]) -> ThresholdResult:
    """Select τ for ``score >= τ`` using only calibration labels."""
    if len(scores) != len(labels) or not scores:
        raise ValueError("scores and labels must be equally sized and non-empty")
    unique_scores = sorted(set(scores))
    candidates = [unique_scores[0] - 1.0, *unique_scores]
    best: ThresholdResult | None = None
    for threshold in candidates:
        predictions = [int(score >= threshold) for score in scores]
        candidate = ThresholdResult(threshold, matthews_corrcoef(predictions, labels), predictions)
        if best is None or candidate.mcc > best.mcc:
            best = candidate
    assert best is not None
    return best


def mean_next_token_log_probability(model, token_ids: list[int], bos_id: int, device: torch.device) -> float:
    """Mean log p(token_t | BOS, token_<t>) for one sentence."""
    if not token_ids:
        raise ValueError("sentence must produce at least one token")
    input_ids = torch.tensor([[bos_id, *token_ids[:-1]]], device=device)
    targets = torch.tensor(token_ids, device=device)
    with torch.inference_mode():
        logits = model(input_ids).logits[0]
        token_log_probs = F.log_softmax(logits, dim=-1).gather(1, targets[:, None]).squeeze(1)
    return token_log_probs.mean().item()


def run(checkpoint: Path = DEFAULT_CHECKPOINT, output_path: Path = REPORT_PATH) -> dict[str, float | int]:
    if not COLA_VALIDATION.is_file():
        raise FileNotFoundError(f"Missing leakage-free CoLA validation split: {COLA_VALIDATION}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_gpt1_tokenizer()
    bos_id = tokenizer.convert_tokens_to_ids(SpecialTokens().bos)
    model = extend_block_size(load_checkpoint(checkpoint, device), 256).to(device).eval()

    rows = read_jsonl(COLA_VALIDATION)
    scores, labels = [], []
    for row in rows:
        token_ids = tokenizer.encode(row["sentence"])
        if len(token_ids) + 1 > model.config.block_size:
            raise ValueError(f"CoLA sentence exceeds model context: {len(token_ids) + 1} tokens")
        scores.append(mean_next_token_log_probability(model, token_ids, bos_id, device))
        labels.append(int(row["label"]))

    threshold_result = select_mcc_threshold(scores, labels)
    result: dict[str, float | int] = {
        "examples": len(rows),
        "threshold": threshold_result.threshold,
        "mcc": threshold_result.mcc,
        "grammatical_predictions": sum(threshold_result.predictions),
        "grammatical_labels": sum(labels),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "# Phase 9.1: CoLA-Style Zero-Shot Grammaticality\n\n"
        f"Checkpoint: `{checkpoint.name}`. Validation: strict leakage-free CoLA ({len(rows):,} examples).\n\n"
        "Score each sentence by mean next-token log-probability, then predict grammatical when `score ≥ τ`. "
        "`τ` is selected to maximize MCC on this validation split; the model receives no classifier head or updates.\n\n"
        f"- Threshold τ: `{threshold_result.threshold:.6f}`\n"
        f"- Calibration MCC: `{threshold_result.mcc:.4f}`\n"
        f"- Predicted grammatical: `{sum(threshold_result.predictions):,}/{len(rows):,}`\n"
        f"- Gold grammatical: `{sum(labels):,}/{len(rows):,}`\n",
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
