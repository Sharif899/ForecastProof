"""End to end evaluation pipeline and quality gates.

One call profiles the data, splits it without leakage, trains a transparent
model, scores it against a dumb baseline, checks slices, drift and
importance, and returns one report object that every exporter can render.
The baseline matters: a model that cannot beat predicting the majority class
has not earned deployment, and the report says so in plain words.
"""

from __future__ import annotations

from typing import Any, Sequence

from .dataset import profile_dataset, quality_checks
from .drift import drift_report
from .errors import DataError, GateError
from .importance import permutation_importance_classification, permutation_importance_regression
from .leakage import leakage_report, split_summary, train_test_split
from .metrics import classification_report, probability_report, regression_report
from .models import (
    FeatureEncoder,
    GaussianNaiveBayes,
    KNearestNeighbours,
    LogisticRegression,
    MajorityBaseline,
    MeanBaseline,
    RidgeRegression,
    cross_validated_scores,
)
from .slices import error_analysis, fairness_summary, slice_classification, slice_regression
from .utils import fingerprint, require_column, require_rows, to_label

CLASSIFICATION_MODELS = ("logistic", "naive_bayes", "knn")


def evaluate_classification(
    rows: Sequence[dict[str, Any]],
    *,
    features: Sequence[str],
    target: str,
    model_kind: str = "logistic",
    test_fraction: float = 0.25,
    seed: int = 42,
    id_column: str | None = None,
    slice_column: str | None = None,
    threshold: float = 0.5,
    include_importance: bool = True,
    include_cross_validation: bool = True,
) -> dict[str, Any]:
    require_rows(rows)
    if model_kind not in CLASSIFICATION_MODELS:
        raise DataError(f"model_kind must be one of {', '.join(CLASSIFICATION_MODELS)}")
    if target in features:
        raise DataError("target cannot also be a feature")
    for column in list(features) + [target]:
        require_column(rows, column)
    labels = [to_label(row.get(target)) for row in rows]
    if len(set(labels)) != 2:
        raise DataError("classification pipeline supports exactly two target classes")
    positive = sorted(set(labels))[1]
    train, test = train_test_split(rows, test_fraction=test_fraction, seed=seed, stratify_by=target)
    quality = quality_checks(rows, target=target, id_column=id_column)
    leakage = leakage_report(train, test, features=features, target=target, id_column=id_column)
    encoder = FeatureEncoder(features)
    train_matrix = encoder.fit_transform(train)
    test_matrix = encoder.transform(test)
    train_labels = [to_label(row.get(target)) for row in train]
    test_labels = [to_label(row.get(target)) for row in test]
    coefficients: list[dict[str, Any]] = []
    if model_kind == "logistic":
        model = LogisticRegression(seed=seed)
        model.fit(train_matrix, train_labels)
        probabilities = model.predict_proba(test_matrix)
        predicted = model.predict(test_matrix, threshold=threshold)
        coefficients = model.coefficients(encoder.output_names)
        training = {"epochs": model.epochs, "final_loss": model.loss_history[-1], "first_loss": model.loss_history[0]}
    elif model_kind == "naive_bayes":
        bayes = GaussianNaiveBayes()
        bayes.fit(train_matrix, train_labels)
        probabilities = [scores.get(positive, 0.0) for scores in bayes.predict_proba(test_matrix)]
        predicted = [positive if value >= threshold else sorted(set(labels))[0] for value in probabilities]
        training = {"classes": bayes.classes, "priors": bayes.priors}
    else:
        neighbours = KNearestNeighbours(k=min(7, len(train)))
        neighbours.fit(train_matrix, train_labels)
        probabilities = neighbours.predict_proba(test_matrix, positive=positive)
        predicted = [positive if value >= threshold else sorted(set(labels))[0] for value in probabilities]
        training = {"k": neighbours.k}
    baseline = MajorityBaseline().fit(train_labels)
    baseline_predicted = baseline.predict(len(test))
    classification = classification_report(test_labels, predicted)
    baseline_report = classification_report(test_labels, baseline_predicted)
    binary_test = [1 if label == positive else 0 for label in test_labels]
    probability = probability_report(binary_test, probabilities)
    scored_rows: list[dict[str, Any]] = []
    for row, guess, score in zip(test, predicted, probabilities):
        copy = dict(row)
        copy["prediction"] = guess
        copy["probability"] = score
        scored_rows.append(copy)
    report: dict[str, Any] = {
        "task": "classification",
        "model_kind": model_kind,
        "target": target,
        "positive_label": positive,
        "features": list(features),
        "seed": seed,
        "threshold": threshold,
        "data_fingerprint": fingerprint(list(rows)),
        "profile": profile_dataset(rows),
        "quality": {key: value for key, value in quality.items() if key != "profile"},
        "split": split_summary(train, test, target),
        "leakage": leakage,
        "encoder": encoder.describe(),
        "training": training,
        "coefficients": coefficients,
        "classification": classification,
        "probability": probability,
        "baseline": {
            "kind": "majority_class",
            "label": baseline.label,
            "rate": baseline.rate,
            "accuracy": baseline_report["accuracy"],
            "macro_f1": baseline_report["macro_f1"],
        },
        "beats_baseline": classification["accuracy"] > baseline_report["accuracy"],
        "errors": error_analysis(scored_rows, target=target, prediction="prediction", probability="probability", limit=10),
    }
    if slice_column is not None:
        report["slices"] = slice_classification(
            scored_rows, slice_column=slice_column, target=target, prediction="prediction",
            probability="probability", positive=positive,
        )
        report["fairness"] = fairness_summary(
            scored_rows, group_column=slice_column, target=target, prediction="prediction", positive=positive
        )
    report["drift"] = drift_report(train, test, list(features))
    if include_cross_validation:
        report["cross_validation"] = cross_validated_scores(
            rows, features, target, folds=5, seed=seed, model_kind=model_kind
        )
    if include_importance:
        def predict_rows(candidate_rows: list[dict[str, Any]]) -> list[str]:
            matrix = encoder.transform(candidate_rows)
            if model_kind == "logistic":
                return model.predict(matrix, threshold=threshold)  # type: ignore[union-attr]
            if model_kind == "naive_bayes":
                scores = [item.get(positive, 0.0) for item in bayes.predict_proba(matrix)]  # type: ignore[union-attr]
            else:
                scores = neighbours.predict_proba(matrix, positive=positive)  # type: ignore[union-attr]
            negative = sorted(set(labels))[0]
            return [positive if value >= threshold else negative for value in scores]

        report["importance"] = permutation_importance_classification(
            test, list(features), target, predict_rows, repeats=3, seed=seed
        )
    report["headline"] = headline_metrics(report)
    return report


def evaluate_regression(
    rows: Sequence[dict[str, Any]],
    *,
    features: Sequence[str],
    target: str,
    test_fraction: float = 0.25,
    seed: int = 42,
    id_column: str | None = None,
    slice_column: str | None = None,
    include_importance: bool = True,
) -> dict[str, Any]:
    require_rows(rows)
    if target in features:
        raise DataError("target cannot also be a feature")
    for column in list(features) + [target]:
        require_column(rows, column)
    train, test = train_test_split(rows, test_fraction=test_fraction, seed=seed)
    quality = quality_checks(rows, target=target, id_column=id_column)
    leakage = leakage_report(train, test, features=features, target=target, id_column=id_column)
    encoder = FeatureEncoder(features)
    train_matrix = encoder.fit_transform(train)
    test_matrix = encoder.transform(test)
    model = RidgeRegression(seed=seed)
    model.fit(train_matrix, [row.get(target) for row in train])
    predicted = model.predict(test_matrix)
    actual = [row.get(target) for row in test]
    regression = regression_report(actual, predicted)
    baseline = MeanBaseline().fit([row.get(target) for row in train])
    baseline_report = regression_report(actual, baseline.predict(len(test)))
    scored_rows = []
    for row, guess in zip(test, predicted):
        copy = dict(row)
        copy["prediction"] = guess
        scored_rows.append(copy)
    report: dict[str, Any] = {
        "task": "regression",
        "model_kind": "ridge",
        "target": target,
        "features": list(features),
        "seed": seed,
        "data_fingerprint": fingerprint(list(rows)),
        "profile": profile_dataset(rows),
        "quality": {key: value for key, value in quality.items() if key != "profile"},
        "split": split_summary(train, test),
        "leakage": leakage,
        "encoder": encoder.describe(),
        "training": {"epochs": model.epochs, "final_loss": model.loss_history[-1], "first_loss": model.loss_history[0]},
        "coefficients": model.coefficients(encoder.output_names),
        "regression": regression,
        "baseline": {"kind": "training_mean", "value": baseline.value, "mae": baseline_report["mae"], "rmse": baseline_report["rmse"]},
        "beats_baseline": regression["mae"] < baseline_report["mae"],
        "drift": drift_report(train, test, list(features)),
    }
    if slice_column is not None:
        report["slices"] = slice_regression(scored_rows, slice_column=slice_column, target=target, prediction="prediction")
    if include_importance:
        def predict_rows(candidate_rows: list[dict[str, Any]]) -> list[float]:
            return model.predict(encoder.transform(candidate_rows))

        report["importance"] = permutation_importance_regression(
            test, list(features), target, predict_rows, repeats=3, seed=seed
        )
    report["headline"] = headline_metrics(report)
    return report


def headline_metrics(report: dict[str, Any]) -> dict[str, float]:
    headline: dict[str, float] = {}
    if report.get("task") == "classification":
        classification = report["classification"]
        probability = report["probability"]
        headline = {
            "accuracy": classification["accuracy"],
            "balanced_accuracy": classification["balanced_accuracy"],
            "macro_f1": classification["macro_f1"],
            "weighted_f1": classification["weighted_f1"],
        }
        for key in ("roc_auc", "average_precision", "log_loss", "brier", "ece", "mce"):
            if probability.get(key) is not None:
                headline[key] = probability[key]
    elif report.get("task") == "regression":
        regression = report["regression"]
        for key in ("mae", "rmse", "r2", "median_absolute_error"):
            headline[key] = regression[key]
        if regression.get("mape") is not None:
            headline["mape"] = regression["mape"]
    if "quality" in report:
        headline["quality_score"] = report["quality"]["score"]
    return headline


def evaluate_gates(headline: dict[str, float], gates: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Check headline metrics against explicit minimum and maximum gates."""
    results: list[dict[str, Any]] = []
    for gate in gates:
        if not isinstance(gate, dict) or "metric" not in gate:
            raise GateError("each gate needs a metric name")
        metric = str(gate["metric"])
        if "min" not in gate and "max" not in gate:
            raise GateError(f"gate for {metric!r} needs a min or a max")
        value = headline.get(metric)
        if value is None:
            results.append({"metric": metric, "value": None, "passed": False, "reason": "metric missing from report"})
            continue
        passed = True
        reasons = []
        if "min" in gate and value < float(gate["min"]):
            passed = False
            reasons.append(f"{value:.6f} is below minimum {float(gate['min']):.6f}")
        if "max" in gate and value > float(gate["max"]):
            passed = False
            reasons.append(f"{value:.6f} exceeds maximum {float(gate['max']):.6f}")
        results.append(
            {"metric": metric, "value": value, "min": gate.get("min"), "max": gate.get("max"), "passed": passed, "reason": "; ".join(reasons) or "within gate"}
        )
    return {
        "passed": all(item["passed"] for item in results) if results else True,
        "gates": results,
        "failed": [item["metric"] for item in results if not item["passed"]],
    }


def compare_reports(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    from .registry import metric_direction

    left_headline = left.get("headline") or headline_metrics(left)
    right_headline = right.get("headline") or headline_metrics(right)
    rows = []
    for metric in sorted(set(left_headline) & set(right_headline)):
        direction = metric_direction(metric)
        left_value = left_headline[metric]
        right_value = right_headline[metric]
        if left_value == right_value:
            winner = "tie"
        elif direction == "higher":
            winner = "left" if left_value > right_value else "right"
        elif direction == "lower":
            winner = "left" if left_value < right_value else "right"
        else:
            winner = "unknown"
        rows.append(
            {"metric": metric, "direction": direction, "left": left_value, "right": right_value, "delta": right_value - left_value, "winner": winner}
        )
    return {
        "left_model": left.get("model_kind"),
        "right_model": right.get("model_kind"),
        "same_data": left.get("data_fingerprint") == right.get("data_fingerprint"),
        "metrics": rows,
    }
