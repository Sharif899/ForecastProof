import unittest

from forecastproof.errors import DataError, ModelError
from forecastproof.importance import partial_dependence, permutation_importance_classification
from forecastproof.models import (
    FeatureEncoder,
    GaussianNaiveBayes,
    KNearestNeighbours,
    LogisticRegression,
    MajorityBaseline,
    MeanBaseline,
    RidgeRegression,
    cross_validated_scores,
)
from forecastproof.pipeline import compare_reports, evaluate_classification, evaluate_gates, evaluate_regression
from forecastproof.slices import error_analysis, fairness_summary, numeric_slice_bins, slice_classification
from forecastproof.synthetic import CLASSIFICATION_FEATURES, REGRESSION_FEATURES, make_classification, make_regression


class ModelTests(unittest.TestCase):
    def test_encoder_numeric_and_category(self):
        rows = [{"age": 20, "city": "Lagos"}, {"age": 40, "city": "Abuja"}, {"age": None, "city": "Kano"}]
        encoder = FeatureEncoder(["age", "city"])
        matrix = encoder.fit_transform(rows)
        self.assertEqual(len(matrix), 3)
        self.assertEqual(len(matrix[0]), len(encoder.output_names))
        unseen = encoder.transform([{"age": 30, "city": "Enugu"}])
        self.assertEqual(len(unseen[0]), len(encoder.output_names))
        self.assertGreater(encoder.unseen_categories, 0)

    def test_logistic_learns_separable_data(self):
        matrix = [[-2], [-1], [1], [2]] * 10
        labels = [0, 0, 1, 1] * 10
        model = LogisticRegression(epochs=300).fit(matrix, labels)
        self.assertEqual(model.predict([[-3], [3]]), ["0", "1"])
        self.assertLess(model.loss_history[-1], model.loss_history[0])

    def test_ridge_learns_line(self):
        matrix = [[float(index)] for index in range(30)]
        targets = [3 * index + 5 for index in range(30)]
        model = RidgeRegression(epochs=600).fit(matrix, targets)
        self.assertAlmostEqual(model.predict([[10.0]])[0], 35, delta=4)

    def test_naive_bayes_and_knn(self):
        matrix = [[0.0], [0.2], [5.0], [5.2]]
        labels = ["a", "a", "b", "b"]
        bayes = GaussianNaiveBayes().fit(matrix, labels)
        self.assertEqual(bayes.predict([[0.1], [5.1]]), ["a", "b"])
        neighbours = KNearestNeighbours(k=1).fit(matrix, labels)
        self.assertEqual(neighbours.predict([[0.1], [5.1]]), ["a", "b"])

    def test_baselines_and_model_errors(self):
        self.assertEqual(MajorityBaseline().fit(["a", "a", "b"]).predict(2), ["a", "a"])
        self.assertEqual(MeanBaseline().fit([2, 4]).predict(1), [3.0])
        with self.assertRaises(ModelError):
            LogisticRegression().fit([[1]], [1])
        with self.assertRaises(ModelError):
            KNearestNeighbours(k=5).fit([[1]], ["a"])

    def test_cross_validation(self):
        rows = make_classification(300, seed=4)
        result = cross_validated_scores(rows, CLASSIFICATION_FEATURES, "approved", folds=3, seed=4)
        self.assertEqual(len(result["folds"]), 3)
        self.assertGreater(result["mean_roc_auc"], 0.55)


class PipelineTests(unittest.TestCase):
    def test_classification_pipeline(self):
        rows = make_classification(600, seed=42)
        report = evaluate_classification(
            rows, features=CLASSIFICATION_FEATURES, target="approved",
            id_column="customer_id", slice_column="region", seed=42,
        )
        self.assertGreater(report["headline"]["roc_auc"], 0.65)
        self.assertTrue(report["beats_baseline"])
        self.assertEqual(report["leakage"]["severity"], "clean")
        self.assertIn("fairness", report)
        self.assertIn("importance", report)
        self.assertIn("cross_validation", report)

    def test_regression_pipeline(self):
        rows = make_regression(500, seed=7)
        report = evaluate_regression(
            rows, features=REGRESSION_FEATURES, target="price",
            id_column="listing_id", slice_column="region", seed=7,
        )
        self.assertGreater(report["headline"]["r2"], 0.8)
        self.assertTrue(report["beats_baseline"])

    def test_pipeline_rejects_target_feature(self):
        rows = make_classification(100, seed=1)
        with self.assertRaises(DataError):
            evaluate_classification(rows, features=["age", "approved"], target="approved")

    def test_naive_bayes_pipeline(self):
        rows = make_classification(400, seed=2)
        report = evaluate_classification(
            rows, features=CLASSIFICATION_FEATURES, target="approved",
            model_kind="naive_bayes", include_importance=False, include_cross_validation=False,
        )
        self.assertIn("accuracy", report["headline"])

    def test_gates_and_compare(self):
        gates = evaluate_gates({"accuracy": 0.8, "ece": 0.2}, [{"metric": "accuracy", "min": 0.7}, {"metric": "ece", "max": 0.1}])
        self.assertFalse(gates["passed"])
        self.assertEqual(gates["failed"], ["ece"])
        compared = compare_reports(
            {"model_kind": "a", "headline": {"accuracy": 0.8, "mae": 2.0}},
            {"model_kind": "b", "headline": {"accuracy": 0.7, "mae": 1.0}},
        )
        winners = {item["metric"]: item["winner"] for item in compared["metrics"]}
        self.assertEqual(winners, {"accuracy": "left", "mae": "right"})


class SliceAndImportanceTests(unittest.TestCase):
    def setUp(self):
        self.rows = []
        for index in range(120):
            group = "a" if index < 60 else "b"
            actual = index % 2
            predicted = actual if index % 5 else 1 - actual
            self.rows.append(
                {"group": group, "y": actual, "pred": predicted, "prob": 0.9 if predicted else 0.1, "age": 20 + index % 50}
            )

    def test_slice_and_fairness(self):
        slices = slice_classification(self.rows, slice_column="group", target="y", prediction="pred", probability="prob")
        self.assertEqual(len(slices["slices"]), 2)
        fairness = fairness_summary(self.rows, group_column="group", target="y", prediction="pred")
        self.assertIn("demographic_parity_ratio", fairness)
        self.assertIn("note", fairness)

    def test_error_analysis_and_bins(self):
        errors = error_analysis(self.rows, target="y", prediction="pred", probability="prob")
        self.assertGreater(errors["mistakes"], 0)
        bins = numeric_slice_bins(self.rows, column="age", target="y", prediction="pred", bins=4)
        self.assertEqual(sum(item["support"] for item in bins["bins"]), 120)

    def test_importance_and_partial_dependence(self):
        rows = [{"signal": index % 2, "noise": index % 7, "y": index % 2} for index in range(100)]
        importance = permutation_importance_classification(
            rows, ["signal", "noise"], "y",
            lambda candidates: [row["signal"] for row in candidates],
            repeats=2, seed=1,
        )
        self.assertEqual(importance["features"][0]["feature"], "signal")
        dependence = partial_dependence(
            rows, "signal",
            lambda candidates: [float(row["signal"]) for row in candidates],
            grid=[0, 1],
        )
        self.assertEqual([item["mean_score"] for item in dependence["curve"]], [0.0, 1.0])


if __name__ == "__main__":
    unittest.main()
