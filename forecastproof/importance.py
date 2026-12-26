"""Permutation importance and partial dependence style summaries.

Permutation importance measures how much a score drops when one column is
shuffled. It is model agnostic and honest about its limits: correlated
columns share credit, so a low score can mean a twin column carried the
signal rather than the column being useless.
"""

from __future__ import annotations

import random
from typing import Any, Callable, Sequence

from .errors import MetricError
from .metrics import accuracy, regression_report, roc_auc
from .stats import mean, stdev
from .utils import require_rows, to_label

PredictLabels = Callable[[list[dict[str, Any]]], Sequence[Any]]
PredictScores = Callable[[list[dict[str, Any]]], Sequence[float]]


def permutation_importance_classification(
    rows: Sequence[dict[str, Any]],
    features: Sequence[str],
    target: str,
    predict: PredictLabels,
    *,
    repeats: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    require_rows(rows)
    if repeats < 1 or repeats > 50:
        raise MetricError("repeats must lie between 1 and 50")
    if not features:
        raise MetricError("importance needs at least one feature")
    actual = [row.get(target) for row in rows]
    baseline = accuracy(actual, list(predict([dict(row) for row in rows])))
    rng = random.Random(seed)
    results: list[dict[str, Any]] = []
    for feature in features:
        drops: list[float] = []
        for _ in range(repeats):
            shuffled_values = [row.get(feature) for row in rows]
            rng.shuffle(shuffled_values)
            permuted = []
            for row, value in zip(rows, shuffled_values):
                copy = dict(row)
                copy[feature] = value
                permuted.append(copy)
            score = accuracy(actual, list(predict(permuted)))
            drops.append(baseline - score)
        results.append(
            {
                "feature": feature,
                "mean_drop": mean(drops),
                "stdev_drop": stdev(drops) if len(drops) > 1 else 0.0,
                "drops": drops,
                "relative_drop": (mean(drops) / baseline) if baseline else 0.0,
            }
        )
    results.sort(key=lambda item: -item["mean_drop"])
    total_positive = sum(max(item["mean_drop"], 0.0) for item in results)
    for item in results:
        item["share"] = (max(item["mean_drop"], 0.0) / total_positive) if total_positive else 0.0
    return {
        "baseline_accuracy": baseline,
        "features": results,
        "repeats": repeats,
        "seed": seed,
        "note": "Correlated columns share credit under permutation. Read ranks, not exact shares.",
    }


def permutation_importance_scores(
    rows: Sequence[dict[str, Any]],
    features: Sequence[str],
    target: str,
    predict_scores: PredictScores,
    *,
    positive: str = "1",
    repeats: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    require_rows(rows)
    if repeats < 1 or repeats > 50:
        raise MetricError("repeats must lie between 1 and 50")
    binary = [1 if to_label(row.get(target)) == positive else 0 for row in rows]
    if sum(binary) in {0, len(binary)}:
        raise MetricError("score importance needs both classes present")
    baseline = roc_auc(binary, list(predict_scores([dict(row) for row in rows])))
    rng = random.Random(seed)
    results = []
    for feature in features:
        drops = []
        for _ in range(repeats):
            shuffled_values = [row.get(feature) for row in rows]
            rng.shuffle(shuffled_values)
            permuted = []
            for row, value in zip(rows, shuffled_values):
                copy = dict(row)
                copy[feature] = value
                permuted.append(copy)
            drops.append(baseline - roc_auc(binary, list(predict_scores(permuted))))
        results.append(
            {
                "feature": feature,
                "mean_drop": mean(drops),
                "stdev_drop": stdev(drops) if len(drops) > 1 else 0.0,
                "drops": drops,
            }
        )
    results.sort(key=lambda item: -item["mean_drop"])
    return {"baseline_roc_auc": baseline, "features": results, "repeats": repeats, "seed": seed}


def permutation_importance_regression(
    rows: Sequence[dict[str, Any]],
    features: Sequence[str],
    target: str,
    predict: PredictScores,
    *,
    repeats: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    require_rows(rows)
    if repeats < 1 or repeats > 50:
        raise MetricError("repeats must lie between 1 and 50")
    actual = [row.get(target) for row in rows]
    baseline = regression_report(actual, list(predict([dict(row) for row in rows])))["mae"]
    rng = random.Random(seed)
    results = []
    for feature in features:
        increases = []
        for _ in range(repeats):
            shuffled_values = [row.get(feature) for row in rows]
            rng.shuffle(shuffled_values)
            permuted = []
            for row, value in zip(rows, shuffled_values):
                copy = dict(row)
                copy[feature] = value
                permuted.append(copy)
            score = regression_report(actual, list(predict(permuted)))["mae"]
            increases.append(score - baseline)
        results.append(
            {
                "feature": feature,
                "mean_mae_increase": mean(increases),
                "stdev_increase": stdev(increases) if len(increases) > 1 else 0.0,
                "increases": increases,
            }
        )
    results.sort(key=lambda item: -item["mean_mae_increase"])
    return {"baseline_mae": baseline, "features": results, "repeats": repeats, "seed": seed}


def partial_dependence(
    rows: Sequence[dict[str, Any]],
    feature: str,
    predict_scores: PredictScores,
    *,
    grid: Sequence[Any] | None = None,
    points: int = 10,
) -> dict[str, Any]:
    """Average predicted score while one feature is swept across a grid."""
    require_rows(rows)
    if grid is None:
        from .stats import quantile
        from .utils import try_float

        numbers = [value for value in (try_float(row.get(feature)) for row in rows) if value is not None]
        if len(numbers) < points:
            raise MetricError("partial dependence needs more numeric values or an explicit grid")
        grid = [quantile(numbers, index / (points - 1)) for index in range(points)]
    if not grid:
        raise MetricError("partial dependence grid cannot be empty")
    curve = []
    for value in grid:
        modified = []
        for row in rows:
            copy = dict(row)
            copy[feature] = value
            modified.append(copy)
        scores = [float(score) for score in predict_scores(modified)]
        curve.append({"value": value, "mean_score": mean(scores), "stdev_score": stdev(scores) if len(scores) > 1 else 0.0})
    return {"feature": feature, "curve": curve, "rows": len(rows)}
