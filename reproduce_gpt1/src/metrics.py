"""Phase 8.6: per-task-family metric functions.

Matthews correlation coefficient (CoLA), accuracy (SST-2, MNLI, QNLI, RTE),
F1 (MRPC, QQP), Pearson correlation (STS-B) -- per README's task/metric
table, itself following each task's own originating paper's convention (see
the "why not use MCC for all" / "why not use PC for all" discussion this
session: accuracy is fine on balanced tasks, F1 and MCC exist specifically
to resist the always-predict-majority-class exploit on imbalanced ones,
Pearson is the only one that applies to STS-B's continuous regression
target). No sklearn/scipy in this environment -- implemented from scratch,
which also fits this project's "understand the mechanics" ethos better than
calling a library would.
"""

from __future__ import annotations

import math
from collections import Counter


def accuracy(predictions: list, labels: list) -> float:
    if len(predictions) != len(labels):
        raise ValueError("predictions and labels must be the same length")
    if not predictions:
        return 0.0
    correct = sum(1 for p, y in zip(predictions, labels) if p == y)
    return correct / len(predictions)


def matthews_corrcoef(predictions: list[int], labels: list[int]) -> float:
    """Binary MCC via the confusion-matrix formula (see the "what is MCC"
    discussion this session). Assumes labels are 0/1.
    """
    if len(predictions) != len(labels):
        raise ValueError("predictions and labels must be the same length")

    tp = sum(1 for p, y in zip(predictions, labels) if p == 1 and y == 1)
    tn = sum(1 for p, y in zip(predictions, labels) if p == 0 and y == 0)
    fp = sum(1 for p, y in zip(predictions, labels) if p == 1 and y == 0)
    fn = sum(1 for p, y in zip(predictions, labels) if p == 0 and y == 1)

    numerator = tp * tn - fp * fn
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    if denominator == 0:
        return 0.0  # degenerate confusion matrix (e.g. only one class ever predicted)
    return numerator / denominator


def f1_score(predictions: list[int], labels: list[int], positive_label: int = 1) -> float:
    """Binary F1 = 2PR/(P+R), for the positive_label class."""
    if len(predictions) != len(labels):
        raise ValueError("predictions and labels must be the same length")

    tp = sum(1 for p, y in zip(predictions, labels) if p == positive_label and y == positive_label)
    fp = sum(1 for p, y in zip(predictions, labels) if p == positive_label and y != positive_label)
    fn = sum(1 for p, y in zip(predictions, labels) if p != positive_label and y == positive_label)

    if tp == 0:
        return 0.0  # no true positives predicted -> precision and recall both 0
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    return 2 * precision * recall / (precision + recall)


def pearson_correlation(predictions: list[float], labels: list[float]) -> float:
    if len(predictions) != len(labels):
        raise ValueError("predictions and labels must be the same length")
    n = len(predictions)
    if n < 2:
        return 0.0

    mean_p = sum(predictions) / n
    mean_y = sum(labels) / n
    cov = sum((p - mean_p) * (y - mean_y) for p, y in zip(predictions, labels))
    std_p = math.sqrt(sum((p - mean_p) ** 2 for p in predictions))
    std_y = math.sqrt(sum((y - mean_y) ** 2 for y in labels))

    if std_p == 0 or std_y == 0:
        return 0.0  # no variance in one side -> correlation undefined, report 0
    return cov / (std_p * std_y)


TASK_METRIC: dict[str, str] = {
    "cola": "mcc",
    "sst2": "accuracy",
    "mrpc": "f1",
    "stsb": "pearson",
    "qqp": "f1",
    "mnli": "accuracy",
    "qnli": "accuracy",
    "rte": "accuracy",
}


def compute_metric(task: str, predictions: list, labels: list) -> float:
    metric = TASK_METRIC[task]
    if metric == "accuracy":
        return accuracy(predictions, labels)
    if metric == "mcc":
        return matthews_corrcoef(predictions, labels)
    if metric == "f1":
        return f1_score(predictions, labels)
    if metric == "pearson":
        return pearson_correlation(predictions, labels)
    raise ValueError(f"unknown metric {metric!r}")


def main() -> None:
    # Sanity checks against hand-computable edge cases before trusting these
    # on real model predictions.
    perfect = ([1, 0, 1, 1, 0], [1, 0, 1, 1, 0])
    inverted = ([0, 1, 0, 0, 1], [1, 0, 1, 1, 0])
    imbalanced_majority_only = ([1, 1, 1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1, 1, 1])  # 7/8 acc, but always predicts 1

    print("=== accuracy ===")
    print(f"perfect: {accuracy(*perfect)} (expect 1.0)")
    print(f"inverted: {accuracy(*inverted)} (expect 0.0)")
    print()

    print("=== matthews_corrcoef ===")
    print(f"perfect: {matthews_corrcoef(*perfect):.4f} (expect 1.0)")
    print(f"inverted: {matthews_corrcoef(*inverted):.4f} (expect -1.0)")
    always_one = ([1] * 8, [1, 1, 1, 1, 1, 1, 1, 0])
    print(f"always predict majority class (acc={accuracy(*always_one):.2f}): mcc={matthews_corrcoef(*always_one):.4f} (expect 0.0 -- no TN ever)")
    print()

    print("=== f1_score ===")
    print(f"perfect: {f1_score(*perfect):.4f} (expect 1.0)")
    print(f"inverted: {f1_score(*inverted):.4f} (expect 0.0)")
    print()

    print("=== pearson_correlation ===")
    perfect_linear = ([1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0])  # y = 2x, perfect positive linear
    inverse_linear = ([1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0])
    print(f"perfect positive linear: {pearson_correlation(*perfect_linear):.4f} (expect 1.0)")
    print(f"perfect negative linear: {pearson_correlation(*inverse_linear):.4f} (expect -1.0)")


if __name__ == "__main__":
    main()
