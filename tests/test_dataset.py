import unittest

from forecastproof.dataset import (
    correlation_matrix,
    infer_type,
    parse_csv_text,
    parse_json_text,
    profile_dataset,
    quality_checks,
    validate_schema,
)
from forecastproof.drift import (
    column_drift,
    drift_report,
    jensen_shannon,
    ks_statistic,
    population_stability_index,
    wasserstein,
)
from forecastproof.errors import DataError
from forecastproof.leakage import (
    group_split,
    leakage_report,
    stratified_folds,
    target_copy_features,
    temporal_leakage,
    time_split,
    train_test_split,
)
from forecastproof.synthetic import make_classification, make_drifted


class DatasetTests(unittest.TestCase):
    def test_parse_csv(self):
        rows = parse_csv_text("age,city\n30,Lagos\n41,Abuja\n")
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["city"], "Lagos")

    def test_parse_csv_rejects_duplicate_headers(self):
        with self.assertRaises(DataError):
            parse_csv_text("age,age\n1,2\n")

    def test_parse_json_shapes(self):
        self.assertEqual(len(parse_json_text('[{"a": 1}]')), 1)
        self.assertEqual(len(parse_json_text('{"rows": [{"a": 1}, {"a": 2}]}')), 2)
        with self.assertRaises(DataError):
            parse_json_text("[1, 2]")

    def test_infer_type(self):
        self.assertEqual(infer_type(["1", "2", "3"]), "integer")
        self.assertEqual(infer_type(["1.5", "2.5"]), "number")
        self.assertEqual(infer_type(["2026-01-01", "2026-01-02"]), "date")
        self.assertEqual(infer_type([None, ""]), "empty")

    def test_profile_and_quality(self):
        rows = make_classification(200, seed=3)
        profile = profile_dataset(rows)
        self.assertEqual(profile["rows"], 200)
        self.assertIn("fingerprint", profile)
        quality = quality_checks(rows, target="approved", id_column="customer_id")
        self.assertIn("score", quality)
        self.assertTrue(0 <= quality["score"] <= 100)

    def test_quality_flags_constant_target(self):
        rows = [{"x": index, "y": 1} for index in range(30)]
        quality = quality_checks(rows, target="y")
        self.assertFalse(quality["passed"])

    def test_correlation_matrix(self):
        rows = [{"a": index, "b": index * 2, "c": 100 - index} for index in range(20)]
        result = correlation_matrix(rows)
        self.assertAlmostEqual(result["matrix"]["a"]["b"], 1.0)
        self.assertAlmostEqual(result["matrix"]["a"]["c"], -1.0)

    def test_schema_validation(self):
        rows = [{"age": 30}, {"age": 200}, {"age": None}]
        schema = {"columns": {"age": {"type": "integer", "required": True, "min": 0, "max": 120}}}
        result = validate_schema(rows, schema)
        self.assertFalse(result["valid"])
        self.assertEqual(result["violation_count"], 2)


class SplitAndLeakageTests(unittest.TestCase):
    def test_stratified_split_keeps_classes(self):
        rows = make_classification(400, seed=5)
        train, test = train_test_split(rows, seed=5, stratify_by="approved")
        self.assertEqual(len(train) + len(test), 400)
        self.assertEqual({row["approved"] for row in test}, {0, 1})

    def test_split_deterministic(self):
        rows = make_classification(100, seed=5)
        first = train_test_split(rows, seed=9)
        second = train_test_split(rows, seed=9)
        self.assertEqual(first, second)

    def test_time_and_group_split(self):
        rows = [{"day": f"2026-01-{index + 1:02d}", "group": "a" if index < 10 else "b", "y": index % 2} for index in range(20)]
        train, test = time_split(rows, "day")
        self.assertLess(train[-1]["day"], test[0]["day"])
        group_train, group_test = group_split(rows, "group", seed=1)
        self.assertFalse({row["group"] for row in group_train} & {row["group"] for row in group_test})

    def test_stratified_folds_cover_all(self):
        folds = stratified_folds([0] * 20 + [1] * 20, folds=4, seed=2)
        self.assertEqual(sorted(index for fold in folds for index in fold), list(range(40)))

    def test_leakage_detects_overlap_and_copy(self):
        rows = [{"x": index, "copy": index % 2, "y": index % 2} for index in range(40)]
        report = leakage_report(rows[:30], rows[20:], features=["x", "copy"], target="y")
        self.assertEqual(report["severity"], "fail")
        self.assertTrue(report["target_copies"])

    def test_target_copy_and_temporal(self):
        rows = [{"leak": index % 2, "y": index % 2} for index in range(30)]
        self.assertTrue(target_copy_features(rows, ["leak"], "y"))
        temporal = temporal_leakage([{"day": "2026-02-01"}], [{"day": "2026-01-01"}], "day")
        self.assertFalse(temporal["clean"])

    def test_clean_leakage_report(self):
        rows = make_classification(400, seed=11)
        train, test = train_test_split(rows, seed=11, stratify_by="approved")
        report = leakage_report(
            train, test,
            features=["age", "income", "utilisation"],
            target="approved", id_column="customer_id",
        )
        self.assertEqual(report["severity"], "clean")


class DriftTests(unittest.TestCase):
    def test_psi_stable_and_shifted(self):
        reference = list(range(100))
        stable = population_stability_index(reference, list(range(100)))
        shifted = population_stability_index(reference, list(range(80, 180)))
        self.assertLess(stable["psi"], 0.01)
        self.assertGreater(shifted["psi"], stable["psi"])

    def test_ks_and_wasserstein(self):
        same = ks_statistic([1, 2, 3], [1, 2, 3])
        self.assertEqual(same["statistic"], 0.0)
        self.assertGreater(ks_statistic([1, 2, 3], [10, 11, 12])["statistic"], 0.9)
        self.assertAlmostEqual(wasserstein([0], [10]), 10.0)

    def test_jensen_shannon(self):
        self.assertAlmostEqual(jensen_shannon(["a", "b"], ["a", "b"])["divergence_bits"], 0.0)
        self.assertGreater(jensen_shannon(["a", "a"], ["b", "b"])["divergence_bits"], 0.9)

    def test_drift_report(self):
        reference = make_classification(500, seed=1)
        current = make_drifted(500, seed=2)
        report = drift_report(reference, current, ["age", "region"])
        self.assertIn(report["worst_severity"], {"stable", "moderate", "major"})
        numeric = column_drift(reference, current, "age")
        self.assertEqual(numeric["kind"], "numeric")
        categorical = column_drift(reference, current, "region")
        self.assertEqual(categorical["kind"], "categorical")


if __name__ == "__main__":
    unittest.main()
