"""Distribution drift: PSI, Kolmogorov Smirnov, Jensen Shannon and friends.

Thresholds follow common monitoring practice and are stated in every report:
PSI below 0.1 is stable, 0.1 to 0.25 is moderate, above 0.25 is major.
They are heuristics for triage, not statistical proof, and the report keeps
the raw statistic beside the label so a reader can disagree.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Sequence

from .errors import MetricError
from .stats import mean, quantile, stdev
from .utils import is_missing, require_column, require_rows, safe_ratio, to_label, try_float

PSI_STABLE = 0.1
PSI_MAJOR = 0.25


def psi_label(value: float) -> str:
    if value < PSI_STABLE:
        return "stable"
    if value < PSI_MAJOR:
        return "moderate"
    return "major"


def _bin_edges(reference: Sequence[float], bins: int) -> list[float]:
    edges = []
    for index in range(1, bins):
        edges.append(quantile(reference, index / bins))
    unique: list[float] = []
    for edge in edges:
        if not unique or edge > unique[-1]:
            unique.append(edge)
    return unique


def _bin_shares(values: Sequence[float], edges: Sequence[float]) -> list[float]:
    counts = [0] * (len(edges) + 1)
    for value in values:
        placed = False
        for index, edge in enumerate(edges):
            if value <= edge:
                counts[index] += 1
                placed = True
                break
        if not placed:
            counts[-1] += 1
    total = len(values)
    return [count / total for count in counts]


def population_stability_index(reference: Sequence[Any], current: Sequence[Any], *, bins: int = 10) -> dict[str, Any]:
    if bins < 2 or bins > 50:
        raise MetricError("PSI bins must lie between 2 and 50")
    reference_numbers = [value for value in (try_float(item) for item in reference) if value is not None]
    current_numbers = [value for value in (try_float(item) for item in current) if value is not None]
    if len(reference_numbers) < bins or not current_numbers:
        raise MetricError("PSI needs enough numeric reference and current values")
    edges = _bin_edges(reference_numbers, bins)
    expected = _bin_shares(reference_numbers, edges)
    actual = _bin_shares(current_numbers, edges)
    smoothing = 0.0001
    psi = 0.0
    table = []
    for index, (exp_share, act_share) in enumerate(zip(expected, actual)):
        exp_safe = max(exp_share, smoothing)
        act_safe = max(act_share, smoothing)
        contribution = (act_safe - exp_safe) * math.log(act_safe / exp_safe)
        psi += contribution
        table.append(
            {
                "bin": index,
                "expected_share": exp_share,
                "actual_share": act_share,
                "contribution": contribution,
            }
        )
    return {"psi": psi, "label": psi_label(psi), "bins": table, "edges": edges}


def ks_statistic(reference: Sequence[Any], current: Sequence[Any]) -> dict[str, Any]:
    """Two sample Kolmogorov Smirnov statistic with an asymptotic p value."""
    left = sorted(value for value in (try_float(item) for item in reference) if value is not None)
    right = sorted(value for value in (try_float(item) for item in current) if value is not None)
    if not left or not right:
        raise MetricError("KS needs numeric values on both sides")
    points = sorted(set(left + right))
    left_index = 0
    right_index = 0
    statistic = 0.0
    at_value = points[0]
    for point in points:
        while left_index < len(left) and left[left_index] <= point:
            left_index += 1
        while right_index < len(right) and right[right_index] <= point:
            right_index += 1
        gap = abs(left_index / len(left) - right_index / len(right))
        if gap > statistic:
            statistic = gap
            at_value = point
    effective = (len(left) * len(right)) / (len(left) + len(right))
    lam = (math.sqrt(effective) + 0.12 + 0.11 / math.sqrt(effective)) * statistic
    p_value = 0.0
    for term in range(1, 101):
        p_value += 2.0 * ((-1) ** (term - 1)) * math.exp(-2.0 * term * term * lam * lam)
    p_value = max(0.0, min(1.0, p_value))
    return {
        "statistic": statistic,
        "at_value": at_value,
        "p_value_approx": p_value,
        "reference_count": len(left),
        "current_count": len(right),
        "significant_at_0_05": p_value < 0.05,
    }


def jensen_shannon(left_labels: Sequence[Any], right_labels: Sequence[Any]) -> dict[str, Any]:
    left = [to_label(value) for value in left_labels if not is_missing(value)]
    right = [to_label(value) for value in right_labels if not is_missing(value)]
    if not left or not right:
        raise MetricError("Jensen Shannon needs labels on both sides")
    categories = sorted(set(left) | set(right))
    left_counts = Counter(left)
    right_counts = Counter(right)
    divergence = 0.0
    table = []
    for category in categories:
        p = left_counts.get(category, 0) / len(left)
        q = right_counts.get(category, 0) / len(right)
        midpoint = 0.5 * (p + q)
        for share in (p, q):
            if share > 0:
                divergence += 0.5 * share * math.log2(share / midpoint)
        table.append({"category": category, "reference_share": p, "current_share": q, "delta": q - p})
    return {"divergence_bits": divergence, "distance": math.sqrt(max(divergence, 0.0)), "categories": table}


def wasserstein(reference: Sequence[Any], current: Sequence[Any]) -> float:
    """First Wasserstein distance for one dimensional samples."""
    left = sorted(value for value in (try_float(item) for item in reference) if value is not None)
    right = sorted(value for value in (try_float(item) for item in current) if value is not None)
    if not left or not right:
        raise MetricError("Wasserstein needs numeric values on both sides")
    points = sorted(set(left + right))
    total = 0.0
    left_index = 0
    right_index = 0
    for index, point in enumerate(points[:-1]):
        while left_index < len(left) and left[left_index] <= point:
            left_index += 1
        while right_index < len(right) and right[right_index] <= point:
            right_index += 1
        gap = abs(left_index / len(left) - right_index / len(right))
        total += gap * (points[index + 1] - point)
    return total


def mean_shift(reference: Sequence[Any], current: Sequence[Any]) -> dict[str, Any]:
    left = [value for value in (try_float(item) for item in reference) if value is not None]
    right = [value for value in (try_float(item) for item in current) if value is not None]
    if len(left) < 2 or len(right) < 2:
        raise MetricError("mean shift needs at least two numeric values per side")
    left_mean = mean(left)
    right_mean = mean(right)
    pooled = math.sqrt(((len(left) - 1) * stdev(left) ** 2 + (len(right) - 1) * stdev(right) ** 2) / (len(left) + len(right) - 2))
    effect = (right_mean - left_mean) / pooled if pooled > 0 else 0.0
    return {
        "reference_mean": left_mean,
        "current_mean": right_mean,
        "delta": right_mean - left_mean,
        "relative_delta": safe_ratio(right_mean - left_mean, abs(left_mean)) if left_mean != 0 else None,
        "cohens_d": effect,
        "reference_stdev": stdev(left),
        "current_stdev": stdev(right),
    }


def missing_rate_shift(reference: Sequence[Any], current: Sequence[Any]) -> dict[str, Any]:
    if not reference or not current:
        raise MetricError("missing rate shift needs values on both sides")
    left_rate = safe_ratio(sum(1 for value in reference if is_missing(value)), len(reference))
    right_rate = safe_ratio(sum(1 for value in current if is_missing(value)), len(current))
    return {"reference_rate": left_rate, "current_rate": right_rate, "delta": right_rate - left_rate}


def column_drift(reference_rows: Sequence[dict[str, Any]], current_rows: Sequence[dict[str, Any]], column: str) -> dict[str, Any]:
    require_column(reference_rows, column)
    require_column(current_rows, column)
    reference_values = [row.get(column) for row in reference_rows]
    current_values = [row.get(column) for row in current_rows]
    reference_numbers = [value for value in (try_float(item) for item in reference_values) if value is not None]
    present_reference = [value for value in reference_values if not is_missing(value)]
    numeric_share = safe_ratio(len(reference_numbers), len(present_reference))
    result: dict[str, Any] = {
        "column": column,
        "missing": missing_rate_shift(reference_values, current_values),
        "numeric_share": numeric_share,
    }
    if numeric_share >= 0.9 and len(reference_numbers) >= 10:
        result["kind"] = "numeric"
        result["psi"] = population_stability_index(reference_values, current_values)
        result["ks"] = ks_statistic(reference_values, current_values)
        result["wasserstein"] = wasserstein(reference_values, current_values)
        result["mean_shift"] = mean_shift(reference_values, current_values)
        result["severity"] = result["psi"]["label"]
    else:
        result["kind"] = "categorical"
        result["jensen_shannon"] = jensen_shannon(reference_values, current_values)
        divergence = result["jensen_shannon"]["divergence_bits"]
        result["severity"] = "stable" if divergence < 0.05 else "moderate" if divergence < 0.15 else "major"
        reference_categories = {to_label(value) for value in present_reference}
        current_categories = {to_label(row.get(column)) for row in current_rows if not is_missing(row.get(column))}
        result["new_categories"] = sorted(current_categories - reference_categories)
        result["vanished_categories"] = sorted(reference_categories - current_categories)
    return result


def drift_report(
    reference_rows: Sequence[dict[str, Any]],
    current_rows: Sequence[dict[str, Any]],
    columns: Sequence[str],
) -> dict[str, Any]:
    require_rows(reference_rows, context="reference dataset")
    require_rows(current_rows, context="current dataset")
    if not columns:
        raise MetricError("drift report needs at least one column")
    details = [column_drift(reference_rows, current_rows, column) for column in columns]
    rank = {"stable": 0, "moderate": 1, "major": 2}
    worst = max(details, key=lambda item: rank[item["severity"]])
    counts = Counter(item["severity"] for item in details)
    return {
        "reference_rows": len(reference_rows),
        "current_rows": len(current_rows),
        "columns": details,
        "severity_counts": dict(counts),
        "worst_column": worst["column"],
        "worst_severity": worst["severity"],
        "thresholds": {"psi_stable_below": PSI_STABLE, "psi_major_from": PSI_MAJOR},
    }
