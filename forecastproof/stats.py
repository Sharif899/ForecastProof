"""Descriptive statistics implemented from scratch on the standard library.

Definitions are stated once here and reused by profiling, drift, calibration
and fairness so every number in a report means the same thing everywhere.
Quantiles use linear interpolation between closest ranks, the same method
as the common type 7 definition.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Sequence

from .errors import DataError, MetricError
from .utils import is_missing, safe_ratio, try_float


def numeric_values(values: Sequence[Any], *, context: str = "values") -> list[float]:
    numbers: list[float] = []
    for value in values:
        number = try_float(value)
        if number is not None:
            numbers.append(number)
    if not numbers:
        raise MetricError(f"{context} contains no numeric values")
    return numbers


def mean(values: Sequence[float]) -> float:
    if not values:
        raise MetricError("mean of an empty sequence")
    return math.fsum(values) / len(values)


def median(values: Sequence[float]) -> float:
    return quantile(values, 0.5)


def quantile(values: Sequence[float], probability: float) -> float:
    if not values:
        raise MetricError("quantile of an empty sequence")
    if not 0.0 <= probability <= 1.0:
        raise MetricError("quantile probability must lie between 0 and 1")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = probability * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[int(position)]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def variance(values: Sequence[float], *, sample: bool = True) -> float:
    if not values:
        raise MetricError("variance of an empty sequence")
    if sample and len(values) < 2:
        return 0.0
    centre = mean(values)
    total = math.fsum((value - centre) ** 2 for value in values)
    return total / (len(values) - 1 if sample else len(values))


def stdev(values: Sequence[float], *, sample: bool = True) -> float:
    return math.sqrt(variance(values, sample=sample))


def skewness(values: Sequence[float]) -> float:
    if len(values) < 3:
        return 0.0
    centre = mean(values)
    spread = stdev(values, sample=False)
    if spread == 0:
        return 0.0
    return math.fsum(((value - centre) / spread) ** 3 for value in values) / len(values)


def kurtosis(values: Sequence[float]) -> float:
    """Excess kurtosis, so a normal distribution scores near zero."""
    if len(values) < 4:
        return 0.0
    centre = mean(values)
    spread = stdev(values, sample=False)
    if spread == 0:
        return 0.0
    return math.fsum(((value - centre) / spread) ** 4 for value in values) / len(values) - 3.0


def mode(values: Sequence[Any]) -> tuple[Any, int]:
    present = [value for value in values if not is_missing(value)]
    if not present:
        raise MetricError("mode of an empty sequence")
    counts = Counter(str(value) for value in present)
    label, count = max(counts.items(), key=lambda item: (item[1], item[0]))
    for value in present:
        if str(value) == label:
            return value, count
    return label, count


def pearson(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise MetricError("correlation inputs must have equal length")
    if len(left) < 2:
        raise MetricError("correlation needs at least two paired values")
    left_mean = mean(left)
    right_mean = mean(right)
    numerator = math.fsum((a - left_mean) * (b - right_mean) for a, b in zip(left, right))
    denominator = math.sqrt(
        math.fsum((a - left_mean) ** 2 for a in left)
        * math.fsum((b - right_mean) ** 2 for b in right)
    )
    if denominator == 0:
        return 0.0
    return max(-1.0, min(1.0, numerator / denominator))


def ranks(values: Sequence[float]) -> list[float]:
    """Average ranks starting at 1, with ties sharing the mean rank."""
    ordered = sorted(enumerate(values), key=lambda pair: pair[1])
    result = [0.0] * len(values)
    index = 0
    while index < len(ordered):
        end = index
        while end + 1 < len(ordered) and ordered[end + 1][1] == ordered[index][1]:
            end += 1
        average_rank = (index + end) / 2.0 + 1.0
        for position in range(index, end + 1):
            result[ordered[position][0]] = average_rank
        index = end + 1
    return result


def spearman(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise MetricError("correlation inputs must have equal length")
    return pearson(ranks(left), ranks(right))


def entropy(labels: Sequence[Any]) -> float:
    present = [str(value) for value in labels if not is_missing(value)]
    if not present:
        raise MetricError("entropy of an empty sequence")
    counts = Counter(present)
    total = len(present)
    return -math.fsum((count / total) * math.log2(count / total) for count in counts.values())


def describe(values: Sequence[Any]) -> dict[str, Any]:
    """Full numeric summary for one column."""
    numbers = numeric_values(values)
    first = quantile(numbers, 0.25)
    third = quantile(numbers, 0.75)
    return {
        "count": len(numbers),
        "mean": mean(numbers),
        "median": median(numbers),
        "stdev": stdev(numbers),
        "variance": variance(numbers),
        "min": min(numbers),
        "max": max(numbers),
        "range": max(numbers) - min(numbers),
        "q1": first,
        "q3": third,
        "iqr": third - first,
        "p05": quantile(numbers, 0.05),
        "p95": quantile(numbers, 0.95),
        "p99": quantile(numbers, 0.99),
        "skewness": skewness(numbers),
        "kurtosis": kurtosis(numbers),
        "zeros": sum(1 for value in numbers if value == 0),
        "negatives": sum(1 for value in numbers if value < 0),
    }


def outlier_counts(values: Sequence[Any]) -> dict[str, Any]:
    """Count Tukey fence and z score outliers without removing anything."""
    numbers = numeric_values(values)
    first = quantile(numbers, 0.25)
    third = quantile(numbers, 0.75)
    spread = third - first
    low_fence = first - 1.5 * spread
    high_fence = third + 1.5 * spread
    centre = mean(numbers)
    deviation = stdev(numbers)
    tukey = sum(1 for value in numbers if value < low_fence or value > high_fence)
    zscore = 0
    if deviation > 0:
        zscore = sum(1 for value in numbers if abs((value - centre) / deviation) > 3.0)
    return {
        "tukey_outliers": tukey,
        "tukey_rate": safe_ratio(tukey, len(numbers)),
        "zscore_outliers": zscore,
        "low_fence": low_fence,
        "high_fence": high_fence,
    }


def histogram(values: Sequence[Any], bins: int = 10) -> list[dict[str, Any]]:
    if bins <= 0 or bins > 200:
        raise DataError("histogram bins must lie between 1 and 200")
    numbers = numeric_values(values)
    low = min(numbers)
    high = max(numbers)
    if low == high:
        return [{"low": low, "high": high, "count": len(numbers)}]
    width = (high - low) / bins
    counts = [0] * bins
    for value in numbers:
        index = int((value - low) / width)
        if index >= bins:
            index = bins - 1
        counts[index] += 1
    return [
        {"low": low + index * width, "high": low + (index + 1) * width, "count": counts[index]}
        for index in range(bins)
    ]


def value_counts(values: Sequence[Any], limit: int = 20) -> list[dict[str, Any]]:
    if limit <= 0:
        raise DataError("value count limit must be positive")
    present = [str(value) for value in values if not is_missing(value)]
    counts = Counter(present)
    total = len(present)
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return [
        {"value": label, "count": count, "share": safe_ratio(count, total)}
        for label, count in ordered[:limit]
    ]


def gini(values: Sequence[float]) -> float:
    """Gini coefficient for non negative values such as importances."""
    if not values:
        raise MetricError("gini of an empty sequence")
    if any(value < 0 for value in values):
        raise MetricError("gini needs non negative values")
    ordered = sorted(values)
    total = math.fsum(ordered)
    if total == 0:
        return 0.0
    weighted = math.fsum((index + 1) * value for index, value in enumerate(ordered))
    return (2.0 * weighted) / (len(ordered) * total) - (len(ordered) + 1) / len(ordered)
