"""Small honest models implemented from scratch.

These exist so an evaluation run is real end to end on the standard library
alone. They are deliberately transparent baselines and teaching grade
implementations, not replacements for a production training stack, and the
README says so plainly.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from typing import Any, Sequence

from .errors import ModelError
from .stats import mean, stdev
from .utils import is_missing, safe_ratio, to_float, to_label, try_float


class FeatureEncoder:
    """Numeric passthrough plus one hot encoding for categorical columns.

    Categories are learned from training rows only. An unseen category at
    prediction time maps to an all zero block and is counted, never invented.
    """

    def __init__(self, features: Sequence[str], *, max_categories: int = 50) -> None:
        if not features:
            raise ModelError("at least one feature is required")
        if len(set(features)) != len(features):
            raise ModelError("feature names must be unique")
        if max_categories < 2:
            raise ModelError("max_categories must be at least 2")
        self.features = list(features)
        self.max_categories = max_categories
        self.numeric: dict[str, dict[str, float]] = {}
        self.categories: dict[str, list[str]] = {}
        self.output_names: list[str] = []
        self.unseen_categories = 0
        self.fitted = False

    def fit(self, rows: Sequence[dict[str, Any]]) -> "FeatureEncoder":
        if not rows:
            raise ModelError("cannot fit an encoder on zero rows")
        self.numeric = {}
        self.categories = {}
        self.output_names = []
        for feature in self.features:
            values = [row.get(feature) for row in rows]
            present = [value for value in values if not is_missing(value)]
            numbers = [try_float(value) for value in present]
            if present and all(number is not None for number in numbers):
                clean = [float(number) for number in numbers if number is not None]
                centre = mean(clean)
                spread = stdev(clean, sample=False)
                self.numeric[feature] = {
                    "mean": centre,
                    "stdev": spread if spread > 0 else 1.0,
                    "median": sorted(clean)[len(clean) // 2],
                }
                self.output_names.append(feature)
            else:
                counts = Counter(to_label(value) for value in present)
                ordered = [label for label, _ in sorted(counts.items(), key=lambda item: (-item[1], item[0]))]
                kept = ordered[: self.max_categories]
                if len(ordered) > self.max_categories:
                    kept = kept[: self.max_categories - 1] + ["__other__"]
                self.categories[feature] = kept
                self.output_names.extend(f"{feature}={label}" for label in kept)
        self.fitted = True
        return self

    def transform_row(self, row: dict[str, Any]) -> list[float]:
        if not self.fitted:
            raise ModelError("encoder must be fitted before transform")
        vector: list[float] = []
        for feature in self.features:
            value = row.get(feature)
            if feature in self.numeric:
                stats = self.numeric[feature]
                number = try_float(value)
                filled = stats["median"] if number is None else number
                vector.append((filled - stats["mean"]) / stats["stdev"])
            else:
                labels = self.categories[feature]
                label = "__missing__" if is_missing(value) else to_label(value)
                if label not in labels:
                    self.unseen_categories += 1
                    label = "__other__" if "__other__" in labels else ""
                vector.extend(1.0 if label == candidate else 0.0 for candidate in labels)
        return vector

    def transform(self, rows: Sequence[dict[str, Any]]) -> list[list[float]]:
        return [self.transform_row(row) for row in rows]

    def fit_transform(self, rows: Sequence[dict[str, Any]]) -> list[list[float]]:
        return self.fit(rows).transform(rows)

    def describe(self) -> dict[str, Any]:
        return {
            "features": self.features,
            "output_names": self.output_names,
            "numeric_columns": sorted(self.numeric),
            "categorical_columns": {key: value for key, value in self.categories.items()},
            "unseen_categories": self.unseen_categories,
        }


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exponent = math.exp(value)
    return exponent / (1.0 + exponent)


def _dot(left: Sequence[float], right: Sequence[float]) -> float:
    return math.fsum(a * b for a, b in zip(left, right))


def _fit_scaler(matrix: Sequence[Sequence[float]]) -> tuple[list[float], list[float]]:
    """Column means and spreads so gradient descent cannot diverge on raw units."""
    width = len(matrix[0])
    means: list[float] = []
    spreads: list[float] = []
    for index in range(width):
        column = [float(row[index]) for row in matrix]
        if not all(math.isfinite(value) for value in column):
            raise ModelError("training matrix contains a non finite value")
        centre = mean(column)
        spread = stdev(column, sample=False)
        means.append(centre)
        spreads.append(spread if spread > 0 else 1.0)
    return means, spreads


def _apply_scaler(matrix: Sequence[Sequence[float]], means: Sequence[float], spreads: Sequence[float]) -> list[list[float]]:
    scaled_rows: list[list[float]] = []
    for row in matrix:
        if len(row) != len(means):
            raise ModelError("prediction row width does not match training width")
        scaled_rows.append([(float(value) - centre) / spread for value, centre, spread in zip(row, means, spreads)])
    return scaled_rows


class LogisticRegression:
    """Binary logistic regression by full batch gradient descent with L2."""

    def __init__(self, *, learning_rate: float = 0.2, epochs: int = 400, l2: float = 0.01, seed: int = 42) -> None:
        if learning_rate <= 0 or epochs <= 0 or l2 < 0:
            raise ModelError("learning rate and epochs must be positive and l2 cannot be negative")
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.l2 = l2
        self.seed = seed
        self.weights: list[float] = []
        self.bias = 0.0
        self.loss_history: list[float] = []
        self.positive_label = "1"
        self.negative_label = "0"
        self.feature_means: list[float] = []
        self.feature_spreads: list[float] = []

    def fit(self, matrix: Sequence[Sequence[float]], labels: Sequence[Any]) -> "LogisticRegression":
        if not matrix or len(matrix) != len(labels):
            raise ModelError("training matrix and labels must share a non empty length")
        distinct = sorted({to_label(value) for value in labels})
        if len(distinct) != 2:
            raise ModelError("logistic regression needs exactly two classes")
        self.negative_label, self.positive_label = distinct[0], distinct[1]
        targets = [1.0 if to_label(value) == self.positive_label else 0.0 for value in labels]
        width = len(matrix[0])
        if width == 0 or any(len(row) != width for row in matrix):
            raise ModelError("training matrix rows must share a positive width")
        self.feature_means, self.feature_spreads = _fit_scaler(matrix)
        scaled_matrix = _apply_scaler(matrix, self.feature_means, self.feature_spreads)
        rng = random.Random(self.seed)
        self.weights = [rng.uniform(-0.01, 0.01) for _ in range(width)]
        self.bias = 0.0
        self.loss_history = []
        count = len(matrix)
        for _ in range(self.epochs):
            gradients = [0.0] * width
            bias_gradient = 0.0
            loss = 0.0
            for row, target in zip(scaled_matrix, targets):
                probability = _sigmoid(_dot(self.weights, row) + self.bias)
                error = probability - target
                for index, value in enumerate(row):
                    gradients[index] += error * value
                bias_gradient += error
                clipped = min(max(probability, 1e-15), 1.0 - 1e-15)
                loss += -(target * math.log(clipped) + (1.0 - target) * math.log(1.0 - clipped))
            for index in range(width):
                gradient = gradients[index] / count + self.l2 * self.weights[index]
                self.weights[index] -= self.learning_rate * gradient
            self.bias -= self.learning_rate * (bias_gradient / count)
            self.loss_history.append(loss / count)
        return self

    def predict_proba(self, matrix: Sequence[Sequence[float]]) -> list[float]:
        if not self.weights:
            raise ModelError("model must be fitted before prediction")
        probabilities = []
        for row in _apply_scaler(matrix, self.feature_means, self.feature_spreads):
            probabilities.append(_sigmoid(_dot(self.weights, row) + self.bias))
        return probabilities

    def predict(self, matrix: Sequence[Sequence[float]], threshold: float = 0.5) -> list[str]:
        if not 0.0 < threshold < 1.0:
            raise ModelError("threshold must lie between 0 and 1")
        return [self.positive_label if value >= threshold else self.negative_label for value in self.predict_proba(matrix)]

    def coefficients(self, names: Sequence[str]) -> list[dict[str, Any]]:
        if len(names) != len(self.weights):
            raise ModelError("coefficient names must match the weight count")
        pairs = [{"feature": name, "weight": weight} for name, weight in zip(names, self.weights)]
        return sorted(pairs, key=lambda item: -abs(item["weight"]))


class RidgeRegression:
    """Linear regression by gradient descent with L2 regularisation."""

    def __init__(self, *, learning_rate: float = 0.05, epochs: int = 800, l2: float = 0.01, seed: int = 42) -> None:
        if learning_rate <= 0 or epochs <= 0 or l2 < 0:
            raise ModelError("learning rate and epochs must be positive and l2 cannot be negative")
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.l2 = l2
        self.seed = seed
        self.weights: list[float] = []
        self.bias = 0.0
        self.loss_history: list[float] = []
        self.target_mean = 0.0
        self.target_stdev = 1.0
        self.feature_means: list[float] = []
        self.feature_spreads: list[float] = []

    def fit(self, matrix: Sequence[Sequence[float]], targets: Sequence[Any]) -> "RidgeRegression":
        if not matrix or len(matrix) != len(targets):
            raise ModelError("training matrix and targets must share a non empty length")
        values = [to_float(value, context="regression target") for value in targets]
        self.target_mean = mean(values)
        spread = stdev(values, sample=False)
        self.target_stdev = spread if spread > 0 else 1.0
        scaled = [(value - self.target_mean) / self.target_stdev for value in values]
        width = len(matrix[0])
        if width == 0 or any(len(row) != width for row in matrix):
            raise ModelError("training matrix rows must share a positive width")
        self.feature_means, self.feature_spreads = _fit_scaler(matrix)
        scaled_matrix = _apply_scaler(matrix, self.feature_means, self.feature_spreads)
        rng = random.Random(self.seed)
        self.weights = [rng.uniform(-0.01, 0.01) for _ in range(width)]
        self.bias = 0.0
        self.loss_history = []
        count = len(matrix)
        for _ in range(self.epochs):
            gradients = [0.0] * width
            bias_gradient = 0.0
            loss = 0.0
            for row, target in zip(scaled_matrix, scaled):
                guess = _dot(self.weights, row) + self.bias
                error = guess - target
                for index, value in enumerate(row):
                    gradients[index] += 2.0 * error * value
                bias_gradient += 2.0 * error
                loss += error * error
            for index in range(width):
                gradient = gradients[index] / count + self.l2 * self.weights[index]
                self.weights[index] -= self.learning_rate * gradient
            self.bias -= self.learning_rate * (bias_gradient / count)
            self.loss_history.append(loss / count)
        return self

    def predict(self, matrix: Sequence[Sequence[float]]) -> list[float]:
        if not self.weights:
            raise ModelError("model must be fitted before prediction")
        predictions = []
        for row in _apply_scaler(matrix, self.feature_means, self.feature_spreads):
            scaled = _dot(self.weights, row) + self.bias
            predictions.append(scaled * self.target_stdev + self.target_mean)
        return predictions

    def coefficients(self, names: Sequence[str]) -> list[dict[str, Any]]:
        if len(names) != len(self.weights):
            raise ModelError("coefficient names must match the weight count")
        pairs = [{"feature": name, "weight": weight} for name, weight in zip(names, self.weights)]
        return sorted(pairs, key=lambda item: -abs(item["weight"]))


class GaussianNaiveBayes:
    """Gaussian naive Bayes for numeric encoded features."""

    def __init__(self, *, variance_floor: float = 1e-9) -> None:
        if variance_floor <= 0:
            raise ModelError("variance floor must be positive")
        self.variance_floor = variance_floor
        self.classes: list[str] = []
        self.priors: dict[str, float] = {}
        self.means: dict[str, list[float]] = {}
        self.variances: dict[str, list[float]] = {}

    def fit(self, matrix: Sequence[Sequence[float]], labels: Sequence[Any]) -> "GaussianNaiveBayes":
        if not matrix or len(matrix) != len(labels):
            raise ModelError("training matrix and labels must share a non empty length")
        width = len(matrix[0])
        grouped: dict[str, list[Sequence[float]]] = {}
        for row, label in zip(matrix, labels):
            if len(row) != width:
                raise ModelError("training matrix rows must share one width")
            grouped.setdefault(to_label(label), []).append(row)
        if len(grouped) < 2:
            raise ModelError("naive Bayes needs at least two classes")
        self.classes = sorted(grouped)
        for label, rows in grouped.items():
            self.priors[label] = len(rows) / len(matrix)
            self.means[label] = []
            self.variances[label] = []
            for index in range(width):
                column = [row[index] for row in rows]
                centre = mean(column)
                variance = math.fsum((value - centre) ** 2 for value in column) / len(column)
                self.means[label].append(centre)
                self.variances[label].append(max(variance, self.variance_floor))
        return self

    def predict_proba(self, matrix: Sequence[Sequence[float]]) -> list[dict[str, float]]:
        if not self.classes:
            raise ModelError("model must be fitted before prediction")
        results: list[dict[str, float]] = []
        for row in matrix:
            log_scores: dict[str, float] = {}
            for label in self.classes:
                score = math.log(self.priors[label])
                for index, value in enumerate(row):
                    variance = self.variances[label][index]
                    centre = self.means[label][index]
                    score += -0.5 * math.log(2.0 * math.pi * variance)
                    score += -((value - centre) ** 2) / (2.0 * variance)
                log_scores[label] = score
            peak = max(log_scores.values())
            weights = {label: math.exp(score - peak) for label, score in log_scores.items()}
            total = math.fsum(weights.values())
            results.append({label: weight / total for label, weight in weights.items()})
        return results

    def predict(self, matrix: Sequence[Sequence[float]]) -> list[str]:
        return [max(scores, key=lambda label: scores[label]) for scores in self.predict_proba(matrix)]


class KNearestNeighbours:
    """Exact k nearest neighbours with Euclidean distance."""

    def __init__(self, *, k: int = 5) -> None:
        if k <= 0:
            raise ModelError("k must be positive")
        self.k = k
        self.matrix: list[list[float]] = []
        self.labels: list[str] = []

    def fit(self, matrix: Sequence[Sequence[float]], labels: Sequence[Any]) -> "KNearestNeighbours":
        if not matrix or len(matrix) != len(labels):
            raise ModelError("training matrix and labels must share a non empty length")
        if self.k > len(matrix):
            raise ModelError("k cannot exceed the training row count")
        width = len(matrix[0])
        if any(len(row) != width for row in matrix):
            raise ModelError("training matrix rows must share one width")
        self.matrix = [list(row) for row in matrix]
        self.labels = [to_label(value) for value in labels]
        return self

    def _neighbours(self, row: Sequence[float]) -> list[tuple[float, str]]:
        if not self.matrix:
            raise ModelError("model must be fitted before prediction")
        distances = []
        for train_row, label in zip(self.matrix, self.labels):
            if len(row) != len(train_row):
                raise ModelError("prediction row width does not match training width")
            distance = math.sqrt(math.fsum((a - b) ** 2 for a, b in zip(row, train_row)))
            distances.append((distance, label))
        distances.sort(key=lambda pair: (pair[0], pair[1]))
        return distances[: self.k]

    def predict(self, matrix: Sequence[Sequence[float]]) -> list[str]:
        predictions = []
        for row in matrix:
            votes = Counter(label for _, label in self._neighbours(row))
            predictions.append(sorted(votes.items(), key=lambda item: (-item[1], item[0]))[0][0])
        return predictions

    def predict_proba(self, matrix: Sequence[Sequence[float]], positive: str = "1") -> list[float]:
        probabilities = []
        for row in matrix:
            neighbours = self._neighbours(row)
            hits = sum(1 for _, label in neighbours if label == positive)
            probabilities.append(hits / len(neighbours))
        return probabilities


class MajorityBaseline:
    """Predicts the training majority class and its base rate."""

    def __init__(self) -> None:
        self.label = ""
        self.rate = 0.0
        self.distribution: dict[str, float] = {}

    def fit(self, labels: Sequence[Any]) -> "MajorityBaseline":
        if not labels:
            raise ModelError("baseline needs at least one label")
        counts = Counter(to_label(value) for value in labels)
        self.label, count = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0]
        self.rate = count / len(labels)
        self.distribution = {label: value / len(labels) for label, value in sorted(counts.items())}
        return self

    def predict(self, count: int) -> list[str]:
        if not self.label:
            raise ModelError("baseline must be fitted before prediction")
        if count < 0:
            raise ModelError("prediction count cannot be negative")
        return [self.label] * count


class MeanBaseline:
    """Predicts the training mean or median for regression."""

    def __init__(self, *, strategy: str = "mean") -> None:
        if strategy not in {"mean", "median"}:
            raise ModelError("strategy must be mean or median")
        self.strategy = strategy
        self.value = 0.0

    def fit(self, targets: Sequence[Any]) -> "MeanBaseline":
        values = [to_float(value, context="regression target") for value in targets]
        if not values:
            raise ModelError("baseline needs at least one target")
        self.value = mean(values) if self.strategy == "mean" else sorted(values)[len(values) // 2]
        return self

    def predict(self, count: int) -> list[float]:
        if count < 0:
            raise ModelError("prediction count cannot be negative")
        return [self.value] * count


def cross_validated_scores(
    rows: Sequence[dict[str, Any]],
    features: Sequence[str],
    target: str,
    *,
    folds: int = 5,
    seed: int = 42,
    model_kind: str = "logistic",
) -> dict[str, Any]:
    """Stratified cross validation for binary classification."""
    from .leakage import stratified_folds
    from .metrics import accuracy, roc_auc

    if folds < 2 or folds > 20:
        raise ModelError("folds must lie between 2 and 20")
    if model_kind not in {"logistic", "naive_bayes", "knn"}:
        raise ModelError("model_kind must be logistic, naive_bayes or knn")
    labels = [to_label(row.get(target)) for row in rows]
    if len(set(labels)) != 2:
        raise ModelError("cross validation here supports binary targets")
    fold_indices = stratified_folds(labels, folds=folds, seed=seed)
    fold_results: list[dict[str, Any]] = []
    for fold_number, test_indices in enumerate(fold_indices):
        test_set = set(test_indices)
        train_rows = [row for index, row in enumerate(rows) if index not in test_set]
        test_rows = [rows[index] for index in test_indices]
        encoder = FeatureEncoder(features)
        train_matrix = encoder.fit_transform(train_rows)
        test_matrix = encoder.transform(test_rows)
        train_labels = [to_label(row.get(target)) for row in train_rows]
        test_labels = [to_label(row.get(target)) for row in test_rows]
        positive = sorted(set(labels))[1]
        if model_kind == "logistic":
            model = LogisticRegression(seed=seed)
            model.fit(train_matrix, train_labels)
            probabilities = model.predict_proba(test_matrix)
            predicted = model.predict(test_matrix)
        elif model_kind == "naive_bayes":
            bayes = GaussianNaiveBayes()
            bayes.fit(train_matrix, train_labels)
            probabilities = [scores.get(positive, 0.0) for scores in bayes.predict_proba(test_matrix)]
            predicted = bayes.predict(test_matrix)
        else:
            neighbours = KNearestNeighbours(k=min(5, len(train_rows)))
            neighbours.fit(train_matrix, train_labels)
            probabilities = neighbours.predict_proba(test_matrix, positive=positive)
            predicted = neighbours.predict(test_matrix)
        binary = [1 if label == positive else 0 for label in test_labels]
        fold_results.append(
            {
                "fold": fold_number,
                "test_rows": len(test_rows),
                "accuracy": accuracy(test_labels, predicted),
                "roc_auc": roc_auc(binary, probabilities) if 0 < sum(binary) < len(binary) else None,
            }
        )
    accuracies = [item["accuracy"] for item in fold_results]
    aucs = [item["roc_auc"] for item in fold_results if item["roc_auc"] is not None]
    return {
        "model_kind": model_kind,
        "folds": fold_results,
        "mean_accuracy": mean(accuracies),
        "stdev_accuracy": stdev(accuracies) if len(accuracies) > 1 else 0.0,
        "mean_roc_auc": mean(aucs) if aucs else None,
        "seed": seed,
    }
