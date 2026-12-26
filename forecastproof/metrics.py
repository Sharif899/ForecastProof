"""Classification, regression and calibration metrics from scratch.

Conventions are explicit. Division by zero yields 0.0 for precision, recall
and F1 so an absent class never crashes a report, and the support count is
always returned beside the score so the reader can judge it. Probability
metrics clip only inside the logarithm and say so.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Sequence

from .errors import MetricError
from .stats import mean, median, quantile, ranks
from .utils import clamp, safe_ratio, to_float, to_label

EPSILON = 1e-15


def _paired(actual: Sequence[Any], predicted: Sequence[Any]) -> None:
    if len(actual) != len(predicted):
        raise MetricError("actual and predicted must have equal length")
    if not actual:
        raise MetricError("metrics need at least one observation")


def _numeric_pair(actual: Sequence[Any], predicted: Sequence[Any]) -> tuple[list[float], list[float]]:
    _paired(actual, predicted)
    return (
        [to_float(value, context="actual value") for value in actual],
        [to_float(value, context="predicted value") for value in predicted],
    )


def _probabilities(scores: Sequence[Any]) -> list[float]:
    values = [to_float(value, context="probability") for value in scores]
    for value in values:
        if value < 0.0 or value > 1.0:
            raise MetricError("probabilities must lie between 0 and 1")
    return values


def _binary_actual(actual: Sequence[Any], positive: str = "1") -> list[int]:
    labels = [to_label(value) for value in actual]
    distinct = set(labels)
    if not distinct.issubset({"0", "1", positive}):
        raise MetricError(f"binary metrics need labels 0 and 1 or the positive label {positive!r}")
    return [1 if label == positive or (positive == "1" and label == "1") else 0 for label in labels]


def confusion_matrix(actual: Sequence[Any], predicted: Sequence[Any], labels: Sequence[Any] | None = None) -> dict[str, Any]:
    _paired(actual, predicted)
    actual_labels = [to_label(value) for value in actual]
    predicted_labels = [to_label(value) for value in predicted]
    if labels is None:
        ordered = sorted(set(actual_labels) | set(predicted_labels))
    else:
        ordered = [to_label(value) for value in labels]
        if len(set(ordered)) != len(ordered):
            raise MetricError("confusion matrix labels must be unique")
    index = {label: position for position, label in enumerate(ordered)}
    matrix = [[0 for _ in ordered] for _ in ordered]
    for truth, guess in zip(actual_labels, predicted_labels):
        if truth not in index or guess not in index:
            raise MetricError("observation label is outside the declared label set")
        matrix[index[truth]][index[guess]] += 1
    return {"labels": ordered, "matrix": matrix, "total": len(actual_labels)}


def accuracy(actual: Sequence[Any], predicted: Sequence[Any]) -> float:
    _paired(actual, predicted)
    correct = sum(1 for truth, guess in zip(actual, predicted) if to_label(truth) == to_label(guess))
    return correct / len(actual)


def per_class_metrics(actual: Sequence[Any], predicted: Sequence[Any]) -> dict[str, Any]:
    confusion = confusion_matrix(actual, predicted)
    labels = confusion["labels"]
    matrix = confusion["matrix"]
    total = confusion["total"]
    classes: dict[str, Any] = {}
    for position, label in enumerate(labels):
        true_positive = matrix[position][position]
        false_negative = sum(matrix[position]) - true_positive
        false_positive = sum(matrix[row][position] for row in range(len(labels))) - true_positive
        true_negative = total - true_positive - false_negative - false_positive
        precision = safe_ratio(true_positive, true_positive + false_positive)
        recall = safe_ratio(true_positive, true_positive + false_negative)
        specificity = safe_ratio(true_negative, true_negative + false_positive)
        f1 = safe_ratio(2 * precision * recall, precision + recall)
        classes[label] = {
            "support": sum(matrix[position]),
            "predicted": true_positive + false_positive,
            "true_positive": true_positive,
            "false_positive": false_positive,
            "false_negative": false_negative,
            "true_negative": true_negative,
            "precision": precision,
            "recall": recall,
            "specificity": specificity,
            "f1": f1,
        }
    return {"labels": labels, "classes": classes, "confusion": confusion}


def classification_report(actual: Sequence[Any], predicted: Sequence[Any], *, beta: float = 1.0) -> dict[str, Any]:
    if beta <= 0:
        raise MetricError("beta must be positive")
    detail = per_class_metrics(actual, predicted)
    classes = detail["classes"]
    total_support = sum(item["support"] for item in classes.values())

    def weighted(key: str) -> float:
        return safe_ratio(sum(item[key] * item["support"] for item in classes.values()), total_support)

    def macro(key: str) -> float:
        return mean([item[key] for item in classes.values()]) if classes else 0.0

    beta_squared = beta * beta
    for item in classes.values():
        denominator = beta_squared * item["precision"] + item["recall"]
        item["fbeta"] = safe_ratio((1 + beta_squared) * item["precision"] * item["recall"], denominator)
    recalls = [item["recall"] for item in classes.values()]
    return {
        "accuracy": accuracy(actual, predicted),
        "balanced_accuracy": macro("recall"),
        "macro_precision": macro("precision"),
        "macro_recall": macro("recall"),
        "macro_f1": macro("f1"),
        "weighted_precision": weighted("precision"),
        "weighted_recall": weighted("recall"),
        "weighted_f1": weighted("f1"),
        "min_recall": min(recalls) if recalls else 0.0,
        "support": total_support,
        "classes": classes,
        "confusion": detail["confusion"],
    }


def cohens_kappa(actual: Sequence[Any], predicted: Sequence[Any]) -> float:
    confusion = confusion_matrix(actual, predicted)
    matrix = confusion["matrix"]
    total = confusion["total"]
    observed = sum(matrix[index][index] for index in range(len(matrix))) / total
    expected = 0.0
    for index in range(len(matrix)):
        row_total = sum(matrix[index])
        column_total = sum(matrix[row][index] for row in range(len(matrix)))
        expected += (row_total / total) * (column_total / total)
    if expected == 1.0:
        return 1.0 if observed == 1.0 else 0.0
    return (observed - expected) / (1.0 - expected)


def matthews_correlation(actual: Sequence[Any], predicted: Sequence[Any]) -> float:
    """Multiclass Matthews correlation coefficient."""
    confusion = confusion_matrix(actual, predicted)
    matrix = confusion["matrix"]
    total = confusion["total"]
    correct = sum(matrix[index][index] for index in range(len(matrix)))
    row_totals = [sum(row) for row in matrix]
    column_totals = [sum(matrix[row][index] for row in range(len(matrix))) for index in range(len(matrix))]
    numerator = correct * total - sum(row * column for row, column in zip(row_totals, column_totals))
    denominator = math.sqrt(
        (total * total - sum(value * value for value in column_totals))
        * (total * total - sum(value * value for value in row_totals))
    )
    if denominator == 0:
        return 0.0
    return numerator / denominator


def roc_auc(actual: Sequence[Any], scores: Sequence[Any], *, positive: str = "1") -> float:
    """Area under the ROC curve by the rank method, ties handled."""
    _paired(actual, scores)
    truth = _binary_actual(actual, positive)
    values = [to_float(value, context="score") for value in scores]
    positives = sum(truth)
    negatives = len(truth) - positives
    if positives == 0 or negatives == 0:
        raise MetricError("ROC AUC needs both classes present")
    ranked = ranks(values)
    rank_sum = math.fsum(rank for rank, label in zip(ranked, truth) if label == 1)
    return (rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def average_precision(actual: Sequence[Any], scores: Sequence[Any], *, positive: str = "1") -> float:
    _paired(actual, scores)
    truth = _binary_actual(actual, positive)
    values = [to_float(value, context="score") for value in scores]
    positives = sum(truth)
    if positives == 0:
        raise MetricError("average precision needs at least one positive")
    ordered = sorted(zip(values, truth), key=lambda pair: -pair[0])
    hits = 0
    total = 0.0
    index = 0
    while index < len(ordered):
        end = index
        while end + 1 < len(ordered) and ordered[end + 1][0] == ordered[index][0]:
            end += 1
        group_hits = sum(label for _, label in ordered[index : end + 1])
        if group_hits:
            hits += group_hits
            precision_at_group = hits / (end + 1)
            total += precision_at_group * group_hits
        index = end + 1
    return total / positives


def roc_curve(actual: Sequence[Any], scores: Sequence[Any], *, positive: str = "1", points: int = 50) -> list[dict[str, float]]:
    _paired(actual, scores)
    if points < 2 or points > 1000:
        raise MetricError("ROC curve points must lie between 2 and 1000")
    truth = _binary_actual(actual, positive)
    values = [to_float(value, context="score") for value in scores]
    thresholds = sorted(set(values), reverse=True)
    if len(thresholds) > points:
        step = len(thresholds) / points
        thresholds = [thresholds[int(index * step)] for index in range(points)]
    positives = sum(truth)
    negatives = len(truth) - positives
    if positives == 0 or negatives == 0:
        raise MetricError("ROC curve needs both classes present")
    curve = [{"threshold": float("inf"), "tpr": 0.0, "fpr": 0.0}]
    for threshold in thresholds:
        true_positive = sum(1 for label, value in zip(truth, values) if label == 1 and value >= threshold)
        false_positive = sum(1 for label, value in zip(truth, values) if label == 0 and value >= threshold)
        curve.append(
            {
                "threshold": threshold,
                "tpr": true_positive / positives,
                "fpr": false_positive / negatives,
            }
        )
    curve.append({"threshold": float("-inf"), "tpr": 1.0, "fpr": 1.0})
    return curve


def threshold_sweep(actual: Sequence[Any], scores: Sequence[Any], *, positive: str = "1", steps: int = 19) -> dict[str, Any]:
    _paired(actual, scores)
    if steps < 1 or steps > 200:
        raise MetricError("threshold steps must lie between 1 and 200")
    truth = _binary_actual(actual, positive)
    probabilities = _probabilities(scores)
    rows: list[dict[str, Any]] = []
    for index in range(1, steps + 1):
        threshold = index / (steps + 1)
        predicted = [1 if value >= threshold else 0 for value in probabilities]
        report = classification_report(truth, predicted)
        positive_metrics = report["classes"].get("1", {"precision": 0.0, "recall": 0.0, "f1": 0.0})
        rows.append(
            {
                "threshold": threshold,
                "accuracy": report["accuracy"],
                "precision": positive_metrics["precision"],
                "recall": positive_metrics["recall"],
                "f1": positive_metrics["f1"],
                "predicted_positive_rate": safe_ratio(sum(predicted), len(predicted)),
            }
        )
    best = max(rows, key=lambda item: (item["f1"], item["accuracy"])) if rows else None
    return {"rows": rows, "best_by_f1": best}


def log_loss(actual: Sequence[Any], scores: Sequence[Any], *, positive: str = "1") -> float:
    _paired(actual, scores)
    truth = _binary_actual(actual, positive)
    probabilities = _probabilities(scores)
    total = 0.0
    for label, probability in zip(truth, probabilities):
        clipped = clamp(probability, EPSILON, 1.0 - EPSILON)
        total += label * math.log(clipped) + (1 - label) * math.log(1.0 - clipped)
    return -total / len(truth)


def brier_score(actual: Sequence[Any], scores: Sequence[Any], *, positive: str = "1") -> float:
    _paired(actual, scores)
    truth = _binary_actual(actual, positive)
    probabilities = _probabilities(scores)
    return mean([(probability - label) ** 2 for label, probability in zip(truth, probabilities)])


def calibration_bins(actual: Sequence[Any], scores: Sequence[Any], *, bins: int = 10, positive: str = "1") -> list[dict[str, Any]]:
    _paired(actual, scores)
    if bins < 2 or bins > 100:
        raise MetricError("calibration bins must lie between 2 and 100")
    truth = _binary_actual(actual, positive)
    probabilities = _probabilities(scores)
    result: list[dict[str, Any]] = []
    for index in range(bins):
        low = index / bins
        high = (index + 1) / bins
        members = [
            (label, probability)
            for label, probability in zip(truth, probabilities)
            if (low <= probability < high) or (index == bins - 1 and probability == 1.0)
        ]
        if members:
            result.append(
                {
                    "bin": index,
                    "low": low,
                    "high": high,
                    "count": len(members),
                    "mean_probability": mean([probability for _, probability in members]),
                    "observed_rate": mean([float(label) for label, _ in members]),
                    "gap": abs(mean([probability for _, probability in members]) - mean([float(label) for label, _ in members])),
                }
            )
        else:
            result.append(
                {"bin": index, "low": low, "high": high, "count": 0, "mean_probability": None, "observed_rate": None, "gap": None}
            )
    return result


def expected_calibration_error(actual: Sequence[Any], scores: Sequence[Any], *, bins: int = 10, positive: str = "1") -> float:
    table = calibration_bins(actual, scores, bins=bins, positive=positive)
    total = sum(item["count"] for item in table)
    return math.fsum((item["count"] / total) * item["gap"] for item in table if item["count"])


def maximum_calibration_error(actual: Sequence[Any], scores: Sequence[Any], *, bins: int = 10, positive: str = "1") -> float:
    table = calibration_bins(actual, scores, bins=bins, positive=positive)
    gaps = [item["gap"] for item in table if item["count"]]
    return max(gaps) if gaps else 0.0


def probability_report(actual: Sequence[Any], scores: Sequence[Any], *, bins: int = 10, positive: str = "1") -> dict[str, Any]:
    truth = _binary_actual(actual, positive)
    probabilities = _probabilities(scores)
    report: dict[str, Any] = {
        "log_loss": log_loss(actual, scores, positive=positive),
        "brier": brier_score(actual, scores, positive=positive),
        "ece": expected_calibration_error(actual, scores, bins=bins, positive=positive),
        "mce": maximum_calibration_error(actual, scores, bins=bins, positive=positive),
        "base_rate": mean([float(value) for value in truth]),
        "mean_probability": mean(probabilities),
        "calibration_bins": calibration_bins(actual, scores, bins=bins, positive=positive),
        "threshold_sweep": threshold_sweep(actual, scores, positive=positive),
    }
    if 0 < sum(truth) < len(truth):
        report["roc_auc"] = roc_auc(actual, scores, positive=positive)
        report["average_precision"] = average_precision(actual, scores, positive=positive)
    else:
        report["roc_auc"] = None
        report["average_precision"] = None
    return report


def regression_report(actual: Sequence[Any], predicted: Sequence[Any]) -> dict[str, Any]:
    truth, guesses = _numeric_pair(actual, predicted)
    errors = [guess - value for value, guess in zip(truth, guesses)]
    absolute = [abs(error) for error in errors]
    squared = [error * error for error in errors]
    centre = mean(truth)
    total_variance = math.fsum((value - centre) ** 2 for value in truth)
    residual = math.fsum(squared)
    r2 = 1.0 - residual / total_variance if total_variance > 0 else (1.0 if residual == 0 else 0.0)
    mape_terms = [abs(error) / abs(value) for value, error in zip(truth, errors) if value != 0]
    smape_terms = [
        2.0 * abs(error) / (abs(value) + abs(guess))
        for value, guess, error in zip(truth, guesses, errors)
        if abs(value) + abs(guess) > 0
    ]
    within_ten = sum(
        1 for value, guess in zip(truth, guesses) if value != 0 and abs(guess - value) <= 0.1 * abs(value)
    )
    nonzero = sum(1 for value in truth if value != 0)
    return {
        "count": len(truth),
        "mae": mean(absolute),
        "mse": mean(squared),
        "rmse": math.sqrt(mean(squared)),
        "median_absolute_error": median(absolute),
        "max_absolute_error": max(absolute),
        "mean_error": mean(errors),
        "r2": r2,
        "adjusted_r2": None,
        "mape": mean(mape_terms) if mape_terms else None,
        "smape": mean(smape_terms) if smape_terms else None,
        "within_10_percent": safe_ratio(within_ten, nonzero) if nonzero else None,
        "error_p90": quantile(absolute, 0.9),
        "error_p99": quantile(absolute, 0.99),
        "actual_mean": centre,
        "predicted_mean": mean(guesses),
    }


def adjusted_r2(r2: float, observations: int, features: int) -> float:
    if observations <= features + 1:
        raise MetricError("adjusted R2 needs more observations than features plus one")
    if features < 0:
        raise MetricError("feature count cannot be negative")
    return 1.0 - (1.0 - r2) * (observations - 1) / (observations - features - 1)


def pinball_loss(actual: Sequence[Any], predicted: Sequence[Any], quantile_level: float) -> float:
    if not 0.0 < quantile_level < 1.0:
        raise MetricError("pinball quantile must lie between 0 and 1")
    truth, guesses = _numeric_pair(actual, predicted)
    losses = []
    for value, guess in zip(truth, guesses):
        difference = value - guess
        losses.append(max(quantile_level * difference, (quantile_level - 1.0) * difference))
    return mean(losses)


def interval_coverage(actual: Sequence[Any], lower: Sequence[Any], upper: Sequence[Any]) -> dict[str, Any]:
    if not (len(actual) == len(lower) == len(upper)) or not actual:
        raise MetricError("interval inputs must share a non empty length")
    truth = [to_float(value, context="actual value") for value in actual]
    lows = [to_float(value, context="lower bound") for value in lower]
    highs = [to_float(value, context="upper bound") for value in upper]
    for low, high in zip(lows, highs):
        if low > high:
            raise MetricError("interval lower bound exceeds upper bound")
    inside = sum(1 for value, low, high in zip(truth, lows, highs) if low <= value <= high)
    widths = [high - low for low, high in zip(lows, highs)]
    return {"coverage": inside / len(truth), "mean_width": mean(widths), "inside": inside, "count": len(truth)}


def top_k_accuracy(actual: Sequence[Any], ranked_labels: Sequence[Sequence[Any]], k: int) -> float:
    _paired(actual, ranked_labels)
    if k <= 0:
        raise MetricError("k must be positive")
    hits = 0
    for truth, ranking in zip(actual, ranked_labels):
        if to_label(truth) in [to_label(item) for item in ranking[:k]]:
            hits += 1
    return hits / len(actual)


def label_distribution(labels: Sequence[Any]) -> dict[str, Any]:
    if not labels:
        raise MetricError("label distribution needs at least one label")
    counts = Counter(to_label(value) for value in labels)
    total = sum(counts.values())
    return {
        "total": total,
        "classes": {
            label: {"count": count, "share": count / total}
            for label, count in sorted(counts.items())
        },
        "majority_share": max(counts.values()) / total,
        "minority_share": min(counts.values()) / total,
    }
