import math
import unittest

from forecastproof.errors import MetricError
from forecastproof.metrics import (
    accuracy,
    adjusted_r2,
    average_precision,
    brier_score,
    calibration_bins,
    classification_report,
    cohens_kappa,
    confusion_matrix,
    expected_calibration_error,
    interval_coverage,
    label_distribution,
    log_loss,
    matthews_correlation,
    pinball_loss,
    probability_report,
    regression_report,
    roc_auc,
    threshold_sweep,
    top_k_accuracy,
)
from forecastproof.stats import describe, gini, histogram, pearson, quantile, spearman


class ClassificationTests(unittest.TestCase):
    def test_confusion_and_accuracy(self):
        result = confusion_matrix([0, 0, 1, 1], [0, 1, 1, 1])
        self.assertEqual(result["matrix"], [[1, 1], [0, 2]])
        self.assertEqual(accuracy([0, 0, 1, 1], [0, 1, 1, 1]), 0.75)

    def test_perfect_classification(self):
        report = classification_report(["a", "b", "b"], ["a", "b", "b"])
        self.assertEqual(report["accuracy"], 1.0)
        self.assertEqual(report["macro_f1"], 1.0)
        self.assertEqual(cohens_kappa(["a", "b"], ["a", "b"]), 1.0)
        self.assertAlmostEqual(matthews_correlation(["a", "b"], ["a", "b"]), 1.0)

    def test_absent_class_does_not_crash(self):
        report = classification_report([0, 0, 0], [0, 0, 0])
        self.assertEqual(report["classes"]["0"]["recall"], 1.0)

    def test_length_mismatch_raises(self):
        with self.assertRaises(MetricError):
            accuracy([1], [1, 0])

    def test_roc_auc_rank_method(self):
        self.assertEqual(roc_auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]), 0.75)
        self.assertEqual(roc_auc([0, 1], [0.2, 0.9]), 1.0)
        self.assertEqual(roc_auc([0, 1], [0.9, 0.2]), 0.0)

    def test_roc_auc_ties(self):
        self.assertEqual(roc_auc([0, 1], [0.5, 0.5]), 0.5)

    def test_average_precision(self):
        self.assertAlmostEqual(average_precision([1, 0, 1], [0.9, 0.8, 0.7]), (1 + 2 / 3) / 2)

    def test_probability_metrics(self):
        self.assertAlmostEqual(brier_score([1, 0], [0.9, 0.1]), 0.01)
        self.assertLess(log_loss([1, 0], [0.9, 0.1]), log_loss([1, 0], [0.6, 0.4]))
        with self.assertRaises(MetricError):
            brier_score([1], [1.5])

    def test_calibration(self):
        bins = calibration_bins([0, 1], [0.05, 0.95], bins=10)
        self.assertEqual(sum(item["count"] for item in bins), 2)
        self.assertAlmostEqual(expected_calibration_error([0, 1], [0.0, 1.0]), 0.0)
        report = probability_report([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
        self.assertEqual(report["roc_auc"], 1.0)
        self.assertIn("threshold_sweep", report)

    def test_threshold_sweep_best(self):
        sweep = threshold_sweep([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
        self.assertEqual(sweep["best_by_f1"]["f1"], 1.0)

    def test_top_k_and_distribution(self):
        self.assertEqual(top_k_accuracy(["a", "b"], [["a", "b"], ["a", "b"]], 2), 1.0)
        distribution = label_distribution(["a", "a", "b"])
        self.assertAlmostEqual(distribution["majority_share"], 2 / 3)


class RegressionTests(unittest.TestCase):
    def test_perfect_regression(self):
        report = regression_report([1, 2, 3], [1, 2, 3])
        self.assertEqual(report["mae"], 0.0)
        self.assertEqual(report["r2"], 1.0)

    def test_known_errors(self):
        report = regression_report([10, 20], [12, 18])
        self.assertEqual(report["mae"], 2.0)
        self.assertAlmostEqual(report["rmse"], 2.0)
        self.assertEqual(report["mean_error"], 0.0)

    def test_adjusted_r2(self):
        self.assertLess(adjusted_r2(0.9, 100, 5), 0.9)
        with self.assertRaises(MetricError):
            adjusted_r2(0.9, 5, 5)

    def test_pinball_and_interval(self):
        self.assertAlmostEqual(pinball_loss([10], [8], 0.9), 1.8)
        coverage = interval_coverage([5, 15], [0, 0], [10, 10])
        self.assertEqual(coverage["coverage"], 0.5)
        with self.assertRaises(MetricError):
            interval_coverage([5], [10], [0])


class StatsTests(unittest.TestCase):
    def test_quantile_interpolation(self):
        self.assertEqual(quantile([1, 2, 3, 4], 0.5), 2.5)
        self.assertEqual(quantile([5], 0.9), 5)

    def test_correlations(self):
        self.assertAlmostEqual(pearson([1, 2, 3], [2, 4, 6]), 1.0)
        self.assertAlmostEqual(spearman([1, 2, 3], [10, 20, 15]), 0.5)

    def test_describe_histogram_gini(self):
        summary = describe([1, 2, 3, 4])
        self.assertEqual(summary["mean"], 2.5)
        self.assertEqual(sum(item["count"] for item in histogram([1, 2, 3, 4], bins=2)), 4)
        self.assertAlmostEqual(gini([1, 1, 1]), 0.0)
        self.assertGreater(gini([0, 0, 10]), 0.5)


if __name__ == "__main__":
    unittest.main()
