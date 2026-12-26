"""Train test splitting and leakage detection.

Leakage is the quiet way a model looks brilliant in a notebook and fails in
production. Checks here cover exact row overlap, identifier overlap, near
duplicate feature vectors, target copies hiding among features, suspiciously
perfect single feature correlation, and time order violations.
"""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from typing import Any, Sequence

from .errors import DataError
from .stats import pearson
from .utils import columns_of, fingerprint, is_missing, require_column, require_rows, safe_ratio, to_label, try_float


def shuffled_indices(count: int, seed: int = 42) -> list[int]:
    if count <= 0:
        raise DataError("cannot shuffle zero rows")
    indices = list(range(count))
    random.Random(seed).shuffle(indices)
    return indices


def train_test_split(
    rows: Sequence[dict[str, Any]],
    *,
    test_fraction: float = 0.25,
    seed: int = 42,
    stratify_by: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    require_rows(rows)
    if not 0.0 < test_fraction < 1.0:
        raise DataError("test fraction must lie between 0 and 1")
    if len(rows) < 4:
        raise DataError("split needs at least four rows")
    rng = random.Random(seed)
    test_indices: set[int] = set()
    if stratify_by is not None:
        require_column(rows, stratify_by)
        groups: dict[str, list[int]] = defaultdict(list)
        for index, row in enumerate(rows):
            groups[to_label(row.get(stratify_by))].append(index)
        for label in sorted(groups):
            members = list(groups[label])
            rng.shuffle(members)
            take = int(round(len(members) * test_fraction))
            if len(members) > 1:
                take = max(1, min(len(members) - 1, take))
            else:
                take = 0
            test_indices.update(members[:take])
    else:
        order = list(range(len(rows)))
        rng.shuffle(order)
        take = max(1, min(len(rows) - 1, int(round(len(rows) * test_fraction))))
        test_indices = set(order[:take])
    if not test_indices or len(test_indices) == len(rows):
        raise DataError("split produced an empty side, adjust the test fraction")
    train = [dict(row) for index, row in enumerate(rows) if index not in test_indices]
    test = [dict(row) for index, row in enumerate(rows) if index in test_indices]
    return train, test


def time_split(
    rows: Sequence[dict[str, Any]],
    time_column: str,
    *,
    test_fraction: float = 0.25,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    require_rows(rows)
    require_column(rows, time_column)
    if not 0.0 < test_fraction < 1.0:
        raise DataError("test fraction must lie between 0 and 1")
    ordered = sorted(rows, key=lambda row: str(row.get(time_column)))
    cut = max(1, min(len(ordered) - 1, int(round(len(ordered) * (1.0 - test_fraction)))))
    return [dict(row) for row in ordered[:cut]], [dict(row) for row in ordered[cut:]]


def stratified_folds(labels: Sequence[Any], *, folds: int = 5, seed: int = 42) -> list[list[int]]:
    if folds < 2:
        raise DataError("folds must be at least 2")
    if len(labels) < folds:
        raise DataError("folds cannot exceed the row count")
    groups: dict[str, list[int]] = defaultdict(list)
    for index, label in enumerate(labels):
        groups[to_label(label)].append(index)
    smallest = min(len(members) for members in groups.values())
    if smallest < folds:
        raise DataError(f"smallest class has {smallest} rows, fewer than {folds} folds")
    rng = random.Random(seed)
    buckets: list[list[int]] = [[] for _ in range(folds)]
    for label in sorted(groups):
        members = list(groups[label])
        rng.shuffle(members)
        for position, index in enumerate(members):
            buckets[position % folds].append(index)
    return [sorted(bucket) for bucket in buckets]


def group_split(
    rows: Sequence[dict[str, Any]],
    group_column: str,
    *,
    test_fraction: float = 0.25,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split so no group value appears on both sides."""
    require_rows(rows)
    require_column(rows, group_column)
    if not 0.0 < test_fraction < 1.0:
        raise DataError("test fraction must lie between 0 and 1")
    groups = sorted({to_label(row.get(group_column)) for row in rows})
    if len(groups) < 2:
        raise DataError("group split needs at least two groups")
    rng = random.Random(seed)
    shuffled = list(groups)
    rng.shuffle(shuffled)
    target_test_rows = len(rows) * test_fraction
    test_groups: set[str] = set()
    test_rows = 0
    counts = Counter(to_label(row.get(group_column)) for row in rows)
    for group in shuffled:
        if test_rows >= target_test_rows and test_groups:
            break
        if len(test_groups) == len(groups) - 1:
            break
        test_groups.add(group)
        test_rows += counts[group]
    train = [dict(row) for row in rows if to_label(row.get(group_column)) not in test_groups]
    test = [dict(row) for row in rows if to_label(row.get(group_column)) in test_groups]
    if not train or not test:
        raise DataError("group split produced an empty side")
    return train, test


def exact_overlap(train: Sequence[dict[str, Any]], test: Sequence[dict[str, Any]], columns: Sequence[str] | None = None) -> dict[str, Any]:
    if columns is None:
        columns = columns_of(list(train) + list(test))
    train_keys = {fingerprint({column: row.get(column) for column in columns}) for row in train}
    overlap = 0
    for row in test:
        if fingerprint({column: row.get(column) for column in columns}) in train_keys:
            overlap += 1
    return {
        "overlap_rows": overlap,
        "test_rows": len(test),
        "overlap_rate": safe_ratio(overlap, len(test)),
        "columns": list(columns),
    }


def identifier_overlap(train: Sequence[dict[str, Any]], test: Sequence[dict[str, Any]], id_column: str) -> dict[str, Any]:
    train_ids = {to_label(row.get(id_column)) for row in train if not is_missing(row.get(id_column))}
    test_ids = [to_label(row.get(id_column)) for row in test if not is_missing(row.get(id_column))]
    overlap = sum(1 for value in test_ids if value in train_ids)
    return {
        "id_column": id_column,
        "overlap_rows": overlap,
        "distinct_overlap": len(set(test_ids) & train_ids),
        "test_rows": len(test),
        "overlap_rate": safe_ratio(overlap, len(test)),
    }


def near_duplicate_rate(
    train: Sequence[dict[str, Any]],
    test: Sequence[dict[str, Any]],
    features: Sequence[str],
    *,
    tolerance: float = 1e-9,
    max_pairs: int = 200_000,
) -> dict[str, Any]:
    """Share of test rows whose numeric vector matches a train row closely.

    Pairwise work is capped and the cap is reported, so a huge dataset gets
    an honest partial answer instead of a silent hang.
    """
    if tolerance < 0:
        raise DataError("tolerance cannot be negative")
    if max_pairs <= 0:
        raise DataError("max_pairs must be positive")

    def vector(row: dict[str, Any]) -> tuple[float, ...] | None:
        values = []
        for feature in features:
            number = try_float(row.get(feature))
            if number is None:
                return None
            values.append(number)
        return tuple(values)

    train_vectors = [item for item in (vector(row) for row in train) if item is not None]
    test_vectors = [item for item in (vector(row) for row in test) if item is not None]
    if not train_vectors or not test_vectors:
        return {"checked_test_rows": 0, "near_duplicates": 0, "rate": 0.0, "capped": False, "pairs_checked": 0}
    if tolerance == 0:
        train_set = set(train_vectors)
        duplicates = sum(1 for item in test_vectors if item in train_set)
        return {
            "checked_test_rows": len(test_vectors),
            "near_duplicates": duplicates,
            "rate": safe_ratio(duplicates, len(test_vectors)),
            "capped": False,
            "pairs_checked": len(test_vectors),
        }
    duplicates = 0
    pairs = 0
    capped = False
    checked = 0
    for candidate in test_vectors:
        matched = False
        for reference in train_vectors:
            pairs += 1
            if pairs > max_pairs:
                capped = True
                break
            if all(abs(a - b) <= tolerance for a, b in zip(candidate, reference)):
                matched = True
                break
        if capped:
            break
        checked += 1
        if matched:
            duplicates += 1
    return {
        "checked_test_rows": checked,
        "near_duplicates": duplicates,
        "rate": safe_ratio(duplicates, checked),
        "capped": capped,
        "pairs_checked": pairs,
    }


def target_copy_features(rows: Sequence[dict[str, Any]], features: Sequence[str], target: str) -> list[dict[str, Any]]:
    """Features that equal the target, or a simple transform of it."""
    findings: list[dict[str, Any]] = []
    targets = [row.get(target) for row in rows]
    for feature in features:
        if feature == target:
            findings.append({"feature": feature, "kind": "target_itself", "match_rate": 1.0})
            continue
        values = [row.get(feature) for row in rows]
        paired = [(a, b) for a, b in zip(values, targets) if not is_missing(a) and not is_missing(b)]
        if not paired:
            continue
        exact = safe_ratio(sum(1 for a, b in paired if to_label(a) == to_label(b)), len(paired))
        if exact >= 0.98:
            findings.append({"feature": feature, "kind": "target_copy", "match_rate": exact})
            continue
        numeric_pairs = [(try_float(a), try_float(b)) for a, b in paired]
        numeric_pairs = [(a, b) for a, b in numeric_pairs if a is not None and b is not None]
        if len(numeric_pairs) >= 10:
            correlation = pearson([a for a, _ in numeric_pairs], [b for _, b in numeric_pairs])
            if abs(correlation) >= 0.98:
                findings.append(
                    {"feature": feature, "kind": "near_perfect_correlation", "correlation": correlation, "match_rate": exact}
                )
    return findings


def suspicious_feature_names(features: Sequence[str]) -> list[dict[str, Any]]:
    """Name based hints only. A hint is a prompt to inspect, not proof."""
    markers = {
        "target": "name contains target",
        "label": "name contains label",
        "outcome": "name contains outcome",
        "future": "name suggests future information",
        "leak": "name contains leak",
        "post": "name suggests post event information",
        "result": "name contains result",
    }
    findings = []
    for feature in features:
        lowered = feature.lower()
        for marker, detail in markers.items():
            if marker in lowered:
                findings.append({"feature": feature, "kind": "suspicious_name", "detail": detail})
                break
    return findings


def temporal_leakage(train: Sequence[dict[str, Any]], test: Sequence[dict[str, Any]], time_column: str) -> dict[str, Any]:
    train_times = [str(row.get(time_column)) for row in train if not is_missing(row.get(time_column))]
    test_times = [str(row.get(time_column)) for row in test if not is_missing(row.get(time_column))]
    if not train_times or not test_times:
        raise DataError("temporal check needs time values on both sides")
    latest_train = max(train_times)
    earliest_test = min(test_times)
    violations = sum(1 for value in test_times if value < latest_train)
    return {
        "time_column": time_column,
        "latest_train": latest_train,
        "earliest_test": earliest_test,
        "test_rows_before_latest_train": violations,
        "violation_rate": safe_ratio(violations, len(test_times)),
        "clean": violations == 0,
    }


def leakage_report(
    train: Sequence[dict[str, Any]],
    test: Sequence[dict[str, Any]],
    *,
    features: Sequence[str],
    target: str,
    id_column: str | None = None,
    time_column: str | None = None,
) -> dict[str, Any]:
    require_rows(train, context="train split")
    require_rows(test, context="test split")
    if target in features:
        pass
    exact = exact_overlap(train, test, list(features) + [target])
    feature_overlap = exact_overlap(train, test, list(features))
    near = near_duplicate_rate(train, test, list(features))
    copies = target_copy_features(list(train) + list(test), list(features), target)
    names = suspicious_feature_names(list(features))
    report: dict[str, Any] = {
        "train_rows": len(train),
        "test_rows": len(test),
        "exact_overlap": exact,
        "feature_overlap": feature_overlap,
        "near_duplicates": near,
        "target_copies": copies,
        "suspicious_names": names,
    }
    if id_column is not None:
        report["identifier_overlap"] = identifier_overlap(train, test, id_column)
    if time_column is not None:
        report["temporal"] = temporal_leakage(train, test, time_column)
    severity = "clean"
    reasons: list[str] = []
    if exact["overlap_rows"] or feature_overlap["overlap_rows"]:
        severity = "fail"
        reasons.append("exact rows or feature vectors appear on both sides of the split")
    if copies:
        severity = "fail"
        reasons.append("a feature copies or nearly perfectly tracks the target")
    if id_column is not None and report["identifier_overlap"]["overlap_rows"]:
        severity = "fail"
        reasons.append("identifier values appear on both sides of the split")
    if time_column is not None and not report["temporal"]["clean"]:
        if severity != "fail":
            severity = "warn"
        reasons.append("some test rows predate the latest train row")
    if near["rate"] > 0.02 and severity == "clean":
        severity = "warn"
        reasons.append("near duplicate feature vectors cross the split")
    if names and severity == "clean":
        severity = "warn"
        reasons.append("feature names suggest post outcome information, inspect manually")
    report["severity"] = severity
    report["reasons"] = reasons
    report["passed"] = severity != "fail"
    return report


def split_summary(train: Sequence[dict[str, Any]], test: Sequence[dict[str, Any]], target: str | None = None) -> dict[str, Any]:
    summary: dict[str, Any] = {"train_rows": len(train), "test_rows": len(test)}
    if target is not None:
        for name, rows in (("train", train), ("test", test)):
            counts = Counter(to_label(row.get(target)) for row in rows)
            total = sum(counts.values())
            summary[f"{name}_target"] = {
                label: {"count": count, "share": safe_ratio(count, total)}
                for label, count in sorted(counts.items())
            }
    return summary
