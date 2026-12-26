"""Command line interface.

Exit codes are stable for automation: 0 success, 2 usage or data error,
3 a quality gate failed. Every command prints JSON so output can be piped
into another tool without scraping prose.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from .dataset import correlation_matrix, load_dataset, profile_dataset, quality_checks, validate_schema
from .drift import drift_report
from .errors import ForecastProofError
from .leakage import leakage_report, train_test_split
from .pipeline import evaluate_classification, evaluate_gates, evaluate_regression
from .query import run_query
from .registry import Registry
from .report import write_report_bundle
from .synthetic import CLASSIFICATION_FEATURES, REGRESSION_FEATURES, make_classification, make_drifted, make_regression
from .utils import atomic_write_text, clean_number, columns_of


def _print(payload: Any) -> None:
    print(json.dumps(clean_number(payload), indent=2, sort_keys=True))


def _split_list(text: str | None) -> list[str]:
    if not text:
        return []
    return [item.strip() for item in text.split(",") if item.strip()]


def _features_or_default(rows: list[dict[str, Any]], requested: str | None, target: str, exclude: Sequence[str]) -> list[str]:
    if requested:
        return _split_list(requested)
    excluded = {target, *exclude}
    return [column for column in columns_of(rows) if column not in excluded]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="forecastproof", description="ForecastProof model evaluation with proof")
    subparsers = parser.add_subparsers(dest="command", required=True)

    profile = subparsers.add_parser("profile", help="Profile a CSV or JSON dataset")
    profile.add_argument("input")
    profile.add_argument("--target")
    profile.add_argument("--id-column", dest="id_column")

    evaluate = subparsers.add_parser("evaluate", help="Train and evaluate a transparent model")
    evaluate.add_argument("input")
    evaluate.add_argument("--target", required=True)
    evaluate.add_argument("--features", help="Comma separated feature names")
    evaluate.add_argument("--task", choices=["classification", "regression"], default="classification")
    evaluate.add_argument("--model", choices=["logistic", "naive_bayes", "knn"], default="logistic")
    evaluate.add_argument("--id-column", dest="id_column")
    evaluate.add_argument("--slice-column", dest="slice_column")
    evaluate.add_argument("--seed", type=int, default=42)
    evaluate.add_argument("--test-fraction", type=float, default=0.25)
    evaluate.add_argument("--out", help="Directory for JSON CSV and HTML report bundle")
    evaluate.add_argument("--registry", help="Registry JSON path to record this experiment")
    evaluate.add_argument("--name", help="Experiment name for the registry")
    evaluate.add_argument("--gate", action="append", default=[], help="Gate such as accuracy>=0.7 or ece<=0.1")

    demo = subparsers.add_parser("demo", help="Run the labelled synthetic demo end to end")
    demo.add_argument("--rows", type=int, default=1200)
    demo.add_argument("--seed", type=int, default=42)
    demo.add_argument("--out", help="Directory for report bundles")

    query = subparsers.add_parser("query", help="Run a SQL style cohort query")
    query.add_argument("input")
    query.add_argument("sql")

    drift = subparsers.add_parser("drift", help="Compare reference and current datasets")
    drift.add_argument("reference")
    drift.add_argument("current")
    drift.add_argument("--columns", help="Comma separated columns, default shared columns")

    leakage = subparsers.add_parser("leakage", help="Split then check leakage")
    leakage.add_argument("input")
    leakage.add_argument("--target", required=True)
    leakage.add_argument("--features")
    leakage.add_argument("--id-column", dest="id_column")
    leakage.add_argument("--seed", type=int, default=42)

    schema = subparsers.add_parser("schema", help="Validate a dataset against a JSON schema file")
    schema.add_argument("input")
    schema.add_argument("schema_file")

    registry = subparsers.add_parser("registry", help="Inspect an experiment registry")
    registry.add_argument("path")
    registry.add_argument("--metric", help="Show a leaderboard for this metric")
    registry.add_argument("--compare", nargs=2, metavar=("LEFT", "RIGHT"))

    correlate = subparsers.add_parser("correlate", help="Numeric correlation matrix")
    correlate.add_argument("input")
    correlate.add_argument("--columns")

    generate = subparsers.add_parser("generate", help="Write labelled synthetic data as CSV")
    generate.add_argument("output")
    generate.add_argument("--kind", choices=["classification", "regression", "drifted"], default="classification")
    generate.add_argument("--rows", type=int, default=1200)
    generate.add_argument("--seed", type=int, default=42)
    return parser


def _parse_gates(items: Sequence[str]) -> list[dict[str, Any]]:
    gates: list[dict[str, Any]] = []
    for item in items:
        if ">=" in item:
            metric, value = item.split(">=", 1)
            gates.append({"metric": metric.strip(), "min": float(value)})
        elif "<=" in item:
            metric, value = item.split("<=", 1)
            gates.append({"metric": metric.strip(), "max": float(value)})
        else:
            raise ForecastProofError(f"gate must look like accuracy>=0.7 or ece<=0.1, found {item!r}")
    return gates


def _write_csv_rows(rows: list[dict[str, Any]], path: str) -> None:
    from .report import to_csv_text

    atomic_write_text(path, to_csv_text(rows))


def run(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "profile":
            rows = load_dataset(args.input)
            payload: dict[str, Any] = {"profile": profile_dataset(rows)}
            payload["quality"] = {
                key: value
                for key, value in quality_checks(rows, target=args.target, id_column=args.id_column).items()
                if key != "profile"
            }
            payload["correlations"] = correlation_matrix(rows) if _has_two_numeric(rows) else None
            _print(payload)
            return 0
        if args.command == "evaluate":
            rows = load_dataset(args.input)
            exclude = [item for item in (args.id_column, args.slice_column) if item]
            features = _features_or_default(rows, args.features, args.target, exclude)
            if args.task == "classification":
                report = evaluate_classification(
                    rows, features=features, target=args.target, model_kind=args.model,
                    seed=args.seed, test_fraction=args.test_fraction,
                    id_column=args.id_column, slice_column=args.slice_column,
                )
            else:
                report = evaluate_regression(
                    rows, features=features, target=args.target, seed=args.seed,
                    test_fraction=args.test_fraction, id_column=args.id_column,
                    slice_column=args.slice_column,
                )
            gates = _parse_gates(args.gate)
            gate_result = evaluate_gates(report["headline"], gates) if gates else None
            if gate_result is not None:
                report["gates"] = gate_result
            if args.out:
                report["report_files"] = write_report_bundle(report, args.out, stem="evaluation")
            if args.registry:
                registry = Registry(args.registry)
                record = registry.register(
                    args.name or f"{args.model} {args.target}",
                    model_kind=report["model_kind"],
                    metrics=report["headline"],
                    config={"seed": args.seed, "test_fraction": args.test_fraction, "task": args.task},
                    data_fingerprint=report["data_fingerprint"],
                    features=features,
                    target=args.target,
                )
                report["registry_record"] = record
            _print(report)
            if gate_result is not None and not gate_result["passed"]:
                return 3
            return 0
        if args.command == "demo":
            classification_rows = make_classification(args.rows, seed=args.seed)
            regression_rows = make_regression(max(200, args.rows * 3 // 4), seed=args.seed + 1)
            drifted_rows = make_drifted(max(200, args.rows * 2 // 3), seed=args.seed + 2)
            classification = evaluate_classification(
                classification_rows, features=CLASSIFICATION_FEATURES, target="approved",
                id_column="customer_id", slice_column="region", seed=args.seed,
            )
            regression = evaluate_regression(
                regression_rows, features=REGRESSION_FEATURES, target="price",
                id_column="listing_id", slice_column="region", seed=args.seed,
            )
            drift = drift_report(classification_rows, drifted_rows, CLASSIFICATION_FEATURES)
            payload = {
                "synthetic": True,
                "note": "All demo rows are synthetic with known signal and deterministic seed.",
                "classification_headline": classification["headline"],
                "classification_baseline": classification["baseline"],
                "classification_leakage": classification["leakage"]["severity"],
                "classification_quality": classification["quality"],
                "cross_validation": classification["cross_validation"],
                "importance": classification["importance"]["features"],
                "fairness": {
                    key: classification["fairness"][key]
                    for key in (
                        "demographic_parity_difference", "demographic_parity_ratio",
                        "equal_opportunity_difference", "accuracy_gap",
                    )
                },
                "regression_headline": regression["headline"],
                "regression_baseline": regression["baseline"],
                "drift": {
                    "worst_column": drift["worst_column"],
                    "worst_severity": drift["worst_severity"],
                    "severity_counts": drift["severity_counts"],
                },
            }
            if args.out:
                payload["report_files"] = {
                    "classification": write_report_bundle(classification, Path(args.out) / "classification", stem="classification"),
                    "regression": write_report_bundle(regression, Path(args.out) / "regression", stem="regression"),
                }
            _print(payload)
            return 0
        if args.command == "query":
            rows = load_dataset(args.input)
            _print(run_query(rows, args.sql))
            return 0
        if args.command == "drift":
            reference = load_dataset(args.reference)
            current = load_dataset(args.current)
            columns = _split_list(args.columns) or [
                column for column in columns_of(reference) if column in set(columns_of(current))
            ]
            _print(drift_report(reference, current, columns))
            return 0
        if args.command == "leakage":
            rows = load_dataset(args.input)
            exclude = [args.id_column] if args.id_column else []
            features = _features_or_default(rows, args.features, args.target, exclude)
            train, test = train_test_split(rows, seed=args.seed, stratify_by=args.target)
            _print(leakage_report(train, test, features=features, target=args.target, id_column=args.id_column))
            return 0
        if args.command == "schema":
            rows = load_dataset(args.input)
            schema_payload = json.loads(Path(args.schema_file).read_text(encoding="utf-8"))
            result = validate_schema(rows, schema_payload)
            _print(result)
            return 0 if result["valid"] else 3
        if args.command == "registry":
            registry = Registry(args.path)
            if args.compare:
                _print(registry.compare(args.compare[0], args.compare[1]))
            elif args.metric:
                _print({"leaderboard": registry.leaderboard(args.metric), "summary": registry.summary()})
            else:
                _print({"summary": registry.summary(), "records": registry.list()})
            return 0
        if args.command == "correlate":
            rows = load_dataset(args.input)
            _print(correlation_matrix(rows, _split_list(args.columns) or None))
            return 0
        if args.command == "generate":
            if args.kind == "classification":
                rows = make_classification(args.rows, seed=args.seed)
            elif args.kind == "regression":
                rows = make_regression(args.rows, seed=args.seed)
            else:
                rows = make_drifted(args.rows, seed=args.seed)
            _write_csv_rows(rows, args.output)
            _print({"written": args.output, "rows": len(rows), "synthetic": True, "kind": args.kind})
            return 0
    except ForecastProofError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 2


def _has_two_numeric(rows: list[dict[str, Any]]) -> bool:
    from .dataset import infer_type

    numeric = [
        column for column in columns_of(rows)
        if infer_type([row.get(column) for row in rows]) in {"integer", "number"}
    ]
    return len(numeric) >= 2


def main() -> None:
    raise SystemExit(run())


if __name__ == "__main__":
    main()
