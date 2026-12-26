"""Slice metrics and group fairness summaries.

A headline metric can hide a failing slice. Every slice reports its support
beside its score, small slices are flagged rather than trusted, and parity
gaps are reported as measurements for a human decision. ForecastProof never
declares a model fair or unfair on its own.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Sequence

from .errors import MetricError
from .metrics import accuracy, classification_report, probability_report, regression_report
from .stats import mean
from .utils import is_missing, require_column, require_rows, safe_ratio, to_label, try_float

MIN_RELIABLE_SUPPORT = 30


def _group_indices(rows: Sequence[dict[str, Any]], column: str) -> dict[str, list[int]]:
    require_column(rows, column)
    groups: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        value = row.get(column)
        label = "__missing__" if is_missing(value) else to_label(value)
        groups[label].append(index)
    return dict(sorted(groups.items()))


def slice_classification(
    rows: Sequence[dict[str, Any]],
    *,
    slice_column: str,
    target: str,
    prediction: str,
    probability: str | None = None,
    positive: str = "1",
) -> dict[str, Any]:
    require_rows(rows)
    for column in (target, prediction):
        require_column(rows, column)
    if probability is not None:
        require_column(rows, probability)
    groups = _group_indices(rows, slice_column)
    slices: list[dict[str, Any]] = []
    for label, indices in groups.items():
        actual = [rows[index].get(target) for index in indices]
        predicted = [rows[index].get(prediction) for index in indices]
        report = classification_report(actual, predicted)
        entry: dict[str, Any] = {
            "slice": label,
            "support": len(indices),
            "share": safe_ratio(len(indices), len(rows)),
            "reliable": len(indices) >= MIN_RELIABLE_SUPPORT,
            "accuracy": report["accuracy"],
            "macro_f1": report["macro_f1"],
            "balanced_accuracy": report["balanced_accuracy"],
            "actual_positive_rate": safe_ratio(
                sum(1 for value in actual if to_label(value) == positive), len(actual)
            ),
            "predicted_positive_rate": safe_ratio(
                sum(1 for value in predicted if to_label(value) == positive), len(predicted)
            ),
        }
        positive_metrics = report["classes"].get(positive)
        if positive_metrics:
            entry["precision"] = positive_metrics["precision"]
            entry["recall"] = positive_metrics["recall"]
            entry["false_positive_rate"] = safe_ratio(
                positive_metrics["false_positive"],
                positive_metrics["false_positive"] + positive_metrics["true_negative"],
            )
        if probability is not None:
            scores = [try_float(rows[index].get(probability)) for index in indices]
            if all(score is not None for score in scores):
                binary = [1 if to_label(value) == positive else 0 for value in actual]
                entry["probability"] = probability_report(binary, [float(score) for score in scores if score is not None])
        slices.append(entry)
    reliable = [item for item in slices if item["reliable"]] or slices
    accuracies = [item["accuracy"] for item in reliable]
    return {
        "slice_column": slice_column,
        "slices": slices,
        "worst_slice": min(reliable, key=lambda item: item["accuracy"])["slice"],
        "best_slice": max(reliable, key=lambda item: item["accuracy"])["slice"],
        "accuracy_gap": max(accuracies) - min(accuracies),
        "small_slices": [item["slice"] for item in slices if not item["reliable"]],
        "min_reliable_support": MIN_RELIABLE_SUPPORT,
    }


def slice_regression(
    rows: Sequence[dict[str, Any]],
    *,
    slice_column: str,
    target: str,
    prediction: str,
) -> dict[str, Any]:
    require_rows(rows)
    groups = _group_indices(rows, slice_column)
    slices = []
    for label, indices in groups.items():
        actual = [rows[index].get(target) for index in indices]
        predicted = [rows[index].get(prediction) for index in indices]
        report = regression_report(actual, predicted)
        slices.append(
            {
                "slice": label,
                "support": len(indices),
                "share": safe_ratio(len(indices), len(rows)),
                "reliable": len(indices) >= MIN_RELIABLE_SUPPORT,
                "mae": report["mae"],
                "rmse": report["rmse"],
                "r2": report["r2"],
                "mean_error": report["mean_error"],
            }
        )
    reliable = [item for item in slices if item["reliable"]] or slices
    maes = [item["mae"] for item in reliable]
    return {
        "slice_column": slice_column,
        "slices": slices,
        "worst_slice": max(reliable, key=lambda item: item["mae"])["slice"],
        "mae_gap": max(maes) - min(maes),
        "small_slices": [item["slice"] for item in slices if not item["reliable"]],
    }


def fairness_summary(
    rows: Sequence[dict[str, Any]],
    *,
    group_column: str,
    target: str,
    prediction: str,
    positive: str = "1",
) -> dict[str, Any]:
    """Demographic parity, equal opportunity and equalised odds gaps."""
    detail = slice_classification(
        rows,
        slice_column=group_column,
        target=target,
        prediction=prediction,
        positive=positive,
    )
    slices = detail["slices"]
    if len(slices) < 2:
        raise MetricError("fairness summary needs at least two groups")
    selection_rates = [item["predicted_positive_rate"] for item in slices]
    recalls = [item.get("recall", 0.0) for item in slices]
    false_positive_rates = [item.get("false_positive_rate", 0.0) for item in slices]
    smallest_selection = min(selection_rates)
    largest_selection = max(selection_rates)
    return {
        "group_column": group_column,
        "groups": slices,
        "demographic_parity_difference": largest_selection - smallest_selection,
        "demographic_parity_ratio": safe_ratio(smallest_selection, largest_selection) if largest_selection else 1.0,
        "equal_opportunity_difference": max(recalls) - min(recalls),
        "false_positive_rate_difference": max(false_positive_rates) - min(false_positive_rates),
        "equalised_odds_difference": max(max(recalls) - min(recalls), max(false_positive_rates) - min(false_positive_rates)),
        "accuracy_gap": detail["accuracy_gap"],
        "small_groups": detail["small_slices"],
        "note": "Gaps are measurements for human review. Small groups carry wide uncertainty and a gap alone does not prove unfair treatment.",
    }


def error_analysis(
    rows: Sequence[dict[str, Any]],
    *,
    target: str,
    prediction: str,
    probability: str | None = None,
    limit: int = 20,
) -> dict[str, Any]:
    """Most confident mistakes first, because those teach the most."""
    require_rows(rows)
    if limit <= 0 or limit > 500:
        raise MetricError("error analysis limit must lie between 1 and 500")
    mistakes: list[dict[str, Any]] = []
    correct = 0
    for index, row in enumerate(rows):
        actual = to_label(row.get(target))
        predicted = to_label(row.get(prediction))
        if actual == predicted:
            correct += 1
            continue
        confidence = None
        if probability is not None:
            score = try_float(row.get(probability))
            if score is not None:
                confidence = score if predicted == "1" else 1.0 - score
        mistakes.append(
            {
                "row_index": index,
                "actual": actual,
                "predicted": predicted,
                "confidence": confidence,
                "row": dict(row),
            }
        )
    mistakes.sort(key=lambda item: -(item["confidence"] or 0.0))
    confusion_pairs: dict[str, int] = defaultdict(int)
    for item in mistakes:
        confusion_pairs[f"{item['actual']} to {item['predicted']}"] += 1
    return {
        "total": len(rows),
        "correct": correct,
        "mistakes": len(mistakes),
        "error_rate": safe_ratio(len(mistakes), len(rows)),
        "confusion_pairs": dict(sorted(confusion_pairs.items(), key=lambda pair: -pair[1])),
        "top_mistakes": mistakes[:limit],
    }


def numeric_slice_bins(
    rows: Sequence[dict[str, Any]],
    *,
    column: str,
    target: str,
    prediction: str,
    bins: int = 5,
) -> dict[str, Any]:
    """Accuracy across quantile bins of a numeric column."""
    require_rows(rows)
    if bins < 2 or bins > 20:
        raise MetricError("slice bins must lie between 2 and 20")
    values = [(index, try_float(row.get(column))) for index, row in enumerate(rows)]
    present = [(index, value) for index, value in values if value is not None]
    if len(present) < bins:
        raise MetricError("not enough numeric values for slice bins")
    ordered = sorted(present, key=lambda pair: pair[1])
    chunk = len(ordered) / bins
    results = []
    for bin_index in range(bins):
        start = int(bin_index * chunk)
        end = int((bin_index + 1) * chunk) if bin_index < bins - 1 else len(ordered)
        members = ordered[start:end]
        indices = [index for index, _ in members]
        actual = [rows[index].get(target) for index in indices]
        predicted = [rows[index].get(prediction) for index in indices]
        results.append(
            {
                "bin": bin_index,
                "low": members[0][1],
                "high": members[-1][1],
                "support": len(indices),
                "accuracy": accuracy(actual, predicted),
                "mean_value": mean([value for _, value in members]),
            }
        )
    return {"column": column, "bins": results}
