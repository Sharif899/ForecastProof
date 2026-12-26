"""Dataset loading, profiling and data quality checks.

Input is CSV or JSON. JSON may be a list of objects or an object holding a
``rows`` or ``data`` list. Nothing is evaluated as code and every file read
passes through the size cap in :mod:`forecastproof.utils`.
"""

from __future__ import annotations

import csv
import io
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from .errors import DataError, SchemaError
from .stats import describe, entropy, histogram, outlier_counts, pearson, value_counts
from .utils import (
    MAX_ROWS,
    columns_of,
    fingerprint,
    is_missing,
    read_text_capped,
    require_column,
    require_rows,
    safe_ratio,
    to_float,
    try_float,
)

INTEGER_PATTERN = re.compile(r"^[+-]?\d+$")
DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}([T ]\d{2}:\d{2}(:\d{2})?)?$")


def parse_csv_text(text: str) -> list[dict[str, Any]]:
    if not text.strip():
        raise DataError("CSV input is empty")
    sample = text[:8192]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=[",", ";", "\t", "|"])
    except csv.Error:
        dialect = csv.excel
    reader = csv.DictReader(io.StringIO(text), dialect=dialect)
    if not reader.fieldnames:
        raise DataError("CSV input has no header row")
    headers = [str(name).strip() for name in reader.fieldnames]
    if any(not header for header in headers):
        raise DataError("CSV header contains an empty column name")
    if len(set(headers)) != len(headers):
        raise DataError("CSV header contains duplicate column names")
    rows: list[dict[str, Any]] = []
    for line_number, raw in enumerate(reader, start=2):
        if None in raw:
            raise DataError(f"CSV line {line_number} has more fields than the header")
        row = {header: raw.get(original) for header, original in zip(headers, reader.fieldnames)}
        if all(is_missing(value) for value in row.values()):
            continue
        rows.append(row)
        if len(rows) > MAX_ROWS:
            raise DataError(f"dataset exceeds the {MAX_ROWS} row safety cap")
    require_rows(rows, context="CSV input")
    return rows


def parse_json_text(text: str) -> list[dict[str, Any]]:
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise DataError(f"JSON input is invalid: {exc.msg} at line {exc.lineno}") from exc
    if isinstance(payload, dict):
        for key in ("rows", "data", "records"):
            if isinstance(payload.get(key), list):
                payload = payload[key]
                break
        else:
            payload = [payload]
    if not isinstance(payload, list) or not payload:
        raise DataError("JSON input must be a non empty list of objects")
    rows: list[dict[str, Any]] = []
    for index, item in enumerate(payload):
        if not isinstance(item, dict):
            raise DataError(f"JSON record {index} is not an object")
        rows.append({str(key): value for key, value in item.items()})
        if len(rows) > MAX_ROWS:
            raise DataError(f"dataset exceeds the {MAX_ROWS} row safety cap")
    require_rows(rows, context="JSON input")
    return rows


def load_dataset(path: str | Path) -> list[dict[str, Any]]:
    target = Path(path)
    text = read_text_capped(target)
    suffix = target.suffix.lower()
    if suffix == ".csv" or suffix == ".tsv":
        return parse_csv_text(text)
    if suffix in {".json", ".jsonl"}:
        if suffix == ".jsonl":
            records = []
            for line_number, line in enumerate(text.splitlines(), start=1):
                if not line.strip():
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise DataError(f"JSON line {line_number} is invalid") from exc
            return parse_json_text(json.dumps(records))
        return parse_json_text(text)
    stripped = text.lstrip()
    if stripped.startswith("[") or stripped.startswith("{"):
        return parse_json_text(text)
    return parse_csv_text(text)


def infer_type(values: Sequence[Any]) -> str:
    present = [value for value in values if not is_missing(value)]
    if not present:
        return "empty"
    if all(isinstance(value, bool) or str(value).strip().lower() in {"true", "false", "yes", "no"} for value in present):
        return "boolean"
    numeric = [try_float(value) for value in present]
    if all(number is not None for number in numeric):
        if all(INTEGER_PATTERN.match(str(value).strip()) or float(value).is_integer() for value in present if not isinstance(value, bool)):
            return "integer"
        return "number"
    if all(DATE_PATTERN.match(str(value).strip()) for value in present):
        return "date"
    unique = len({str(value) for value in present})
    if unique <= 50 and safe_ratio(unique, len(present)) < 0.5:
        return "category"
    return "text"


def profile_column(rows: Sequence[dict[str, Any]], column: str) -> dict[str, Any]:
    require_column(rows, column)
    values = [row.get(column) for row in rows]
    present = [value for value in values if not is_missing(value)]
    missing = len(values) - len(present)
    unique = len({str(value) for value in present})
    kind = infer_type(values)
    profile: dict[str, Any] = {
        "column": column,
        "type": kind,
        "count": len(values),
        "present": len(present),
        "missing": missing,
        "missing_rate": safe_ratio(missing, len(values)),
        "unique": unique,
        "unique_rate": safe_ratio(unique, len(present)),
        "constant": unique <= 1,
        "top_values": value_counts(values, limit=10),
    }
    if kind in {"integer", "number"} and present:
        profile["numeric"] = describe(present)
        profile["outliers"] = outlier_counts(present)
        profile["histogram"] = histogram(present, bins=10)
    if kind in {"category", "boolean", "integer"} and present:
        profile["entropy_bits"] = entropy(present)
    return profile


def profile_dataset(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    require_rows(rows)
    columns = columns_of(rows)
    profiles = [profile_column(rows, column) for column in columns]
    duplicates = duplicate_row_count(rows)
    complete = sum(1 for row in rows if all(not is_missing(row.get(column)) for column in columns))
    return {
        "rows": len(rows),
        "columns": len(columns),
        "column_names": columns,
        "fingerprint": fingerprint(rows),
        "duplicate_rows": duplicates,
        "duplicate_rate": safe_ratio(duplicates, len(rows)),
        "complete_rows": complete,
        "complete_rate": safe_ratio(complete, len(rows)),
        "missing_cells": sum(item["missing"] for item in profiles),
        "constant_columns": [item["column"] for item in profiles if item["constant"]],
        "profiles": profiles,
    }


def duplicate_row_count(rows: Sequence[dict[str, Any]]) -> int:
    seen: set[str] = set()
    duplicates = 0
    for row in rows:
        key = fingerprint(row)
        if key in seen:
            duplicates += 1
        else:
            seen.add(key)
    return duplicates


def quality_checks(
    rows: Sequence[dict[str, Any]],
    *,
    target: str | None = None,
    id_column: str | None = None,
    max_missing_rate: float = 0.2,
    max_duplicate_rate: float = 0.05,
) -> dict[str, Any]:
    """Rule based quality report with pass, warn and fail severities."""
    require_rows(rows)
    if not 0.0 <= max_missing_rate <= 1.0 or not 0.0 <= max_duplicate_rate <= 1.0:
        raise DataError("quality thresholds must lie between 0 and 1")
    profile = profile_dataset(rows)
    findings: list[dict[str, Any]] = []

    def add(rule: str, severity: str, detail: str, column: str | None = None) -> None:
        findings.append({"rule": rule, "severity": severity, "column": column, "detail": detail})

    for item in profile["profiles"]:
        column = item["column"]
        if item["missing_rate"] > max_missing_rate:
            add("missing_rate", "fail", f"missing rate {item['missing_rate']:.3f} exceeds {max_missing_rate:.3f}", column)
        elif item["missing"] > 0:
            add("missing_values", "warn", f"{item['missing']} missing values", column)
        if item["constant"]:
            add("constant_column", "warn", "column holds one distinct value and carries no signal", column)
        if item["type"] in {"integer", "number"} and item.get("outliers", {}).get("tukey_rate", 0) > 0.05:
            add("outlier_rate", "warn", f"Tukey outlier rate {item['outliers']['tukey_rate']:.3f}", column)
        if item["unique_rate"] > 0.98 and len(rows) > 20 and column != id_column:
            add("near_unique", "warn", "column is near unique and may be an identifier leaking into features", column)
    if profile["duplicate_rate"] > max_duplicate_rate:
        add("duplicate_rows", "fail", f"duplicate rate {profile['duplicate_rate']:.3f} exceeds {max_duplicate_rate:.3f}")
    elif profile["duplicate_rows"]:
        add("duplicate_rows", "warn", f"{profile['duplicate_rows']} exact duplicate rows")
    if target is not None:
        require_column(rows, target)
        target_values = [row.get(target) for row in rows if not is_missing(row.get(target))]
        if len(target_values) < len(rows):
            add("target_missing", "fail", f"{len(rows) - len(target_values)} rows have no target value", target)
        counts = Counter(str(value) for value in target_values)
        if len(counts) == 1:
            add("target_constant", "fail", "target holds one class only", target)
        elif len(counts) > 1:
            smallest = min(counts.values())
            largest = max(counts.values())
            if safe_ratio(smallest, largest) < 0.1:
                add("class_imbalance", "warn", f"smallest class {smallest} against largest class {largest}", target)
    if id_column is not None:
        require_column(rows, id_column)
        ids = [str(row.get(id_column)) for row in rows if not is_missing(row.get(id_column))]
        if len(ids) != len(rows):
            add("id_missing", "fail", "identifier column has missing values", id_column)
        if len(set(ids)) != len(ids):
            add("id_duplicate", "fail", f"{len(ids) - len(set(ids))} duplicate identifier values", id_column)
    severities = Counter(item["severity"] for item in findings)
    score = 100.0
    score -= severities.get("fail", 0) * 15.0
    score -= severities.get("warn", 0) * 4.0
    return {
        "score": max(0.0, score),
        "passed": severities.get("fail", 0) == 0,
        "failures": severities.get("fail", 0),
        "warnings": severities.get("warn", 0),
        "findings": findings,
        "profile": profile,
    }


def correlation_matrix(rows: Sequence[dict[str, Any]], columns: Sequence[str] | None = None) -> dict[str, Any]:
    require_rows(rows)
    if columns is None:
        columns = [
            column
            for column in columns_of(rows)
            if infer_type([row.get(column) for row in rows]) in {"integer", "number"}
        ]
    if len(columns) < 2:
        raise DataError("correlation needs at least two numeric columns")
    series: dict[str, list[float | None]] = {}
    for column in columns:
        require_column(rows, column)
        series[column] = [try_float(row.get(column)) for row in rows]
    matrix: dict[str, dict[str, float | None]] = {}
    pairs: list[dict[str, Any]] = []
    for left in columns:
        matrix[left] = {}
        for right in columns:
            paired = [(a, b) for a, b in zip(series[left], series[right]) if a is not None and b is not None]
            if len(paired) < 3:
                matrix[left][right] = None
                continue
            value = pearson([a for a, _ in paired], [b for _, b in paired])
            matrix[left][right] = value
            if left < right:
                pairs.append({"left": left, "right": right, "correlation": value, "pairs": len(paired)})
    pairs.sort(key=lambda item: -abs(item["correlation"]))
    return {"columns": list(columns), "matrix": matrix, "strongest_pairs": pairs}


def validate_schema(rows: Sequence[dict[str, Any]], schema: dict[str, Any]) -> dict[str, Any]:
    """Validate rows against a declared schema.

    Schema shape: ``{"columns": {"age": {"type": "number", "required": true,
    "min": 0, "max": 120, "allowed": [...]}}}``. Every violation is listed
    with its row index instead of stopping at the first problem.
    """
    require_rows(rows)
    if not isinstance(schema, dict) or not isinstance(schema.get("columns"), dict):
        raise SchemaError("schema must be an object with a columns object")
    violations: list[dict[str, Any]] = []
    declared = schema["columns"]
    for column, rule in declared.items():
        if not isinstance(rule, dict):
            raise SchemaError(f"schema rule for {column!r} must be an object")
        expected = rule.get("type")
        for index, row in enumerate(rows):
            value = row.get(column)
            if is_missing(value):
                if rule.get("required"):
                    violations.append({"row": index, "column": column, "rule": "required", "value": None})
                continue
            if expected in {"number", "integer"}:
                number = try_float(value)
                if number is None:
                    violations.append({"row": index, "column": column, "rule": "type", "value": value})
                    continue
                if expected == "integer" and not float(number).is_integer():
                    violations.append({"row": index, "column": column, "rule": "integer", "value": value})
                if "min" in rule and number < to_float(rule["min"], context="schema min"):
                    violations.append({"row": index, "column": column, "rule": "min", "value": value})
                if "max" in rule and number > to_float(rule["max"], context="schema max"):
                    violations.append({"row": index, "column": column, "rule": "max", "value": value})
            if "allowed" in rule and str(value) not in {str(item) for item in rule["allowed"]}:
                violations.append({"row": index, "column": column, "rule": "allowed", "value": value})
            if "pattern" in rule:
                try:
                    matched = re.search(str(rule["pattern"]), str(value)) is not None
                except re.error as exc:
                    raise SchemaError(f"schema pattern for {column!r} is invalid") from exc
                if not matched:
                    violations.append({"row": index, "column": column, "rule": "pattern", "value": value})
    if schema.get("strict_columns"):
        for column in columns_of(rows):
            if column not in declared:
                violations.append({"row": None, "column": column, "rule": "unexpected_column", "value": None})
    return {
        "valid": not violations,
        "violations": violations,
        "violation_count": len(violations),
        "rows_checked": len(rows),
        "columns_checked": len(declared),
    }


def select_columns(rows: Sequence[dict[str, Any]], columns: Sequence[str]) -> list[dict[str, Any]]:
    for column in columns:
        require_column(rows, column)
    return [{column: row.get(column) for column in columns} for row in rows]


def drop_missing(rows: Sequence[dict[str, Any]], columns: Sequence[str]) -> list[dict[str, Any]]:
    for column in columns:
        require_column(rows, column)
    return [dict(row) for row in rows if all(not is_missing(row.get(column)) for column in columns)]
