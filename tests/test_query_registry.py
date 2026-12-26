import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from forecastproof.cli import run
from forecastproof.errors import QueryError, RegistryError
from forecastproof.query import cohort_summary, parse_query, run_query
from forecastproof.registry import Registry, compare_records
from forecastproof.report import flatten, metrics_csv_rows, to_csv_text, to_html_text, write_report_bundle
from forecastproof.synthetic import make_classification, make_regression


class QueryTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {"city": "Lagos", "age": 30, "approved": 1, "income": 50000},
            {"city": "Lagos", "age": 22, "approved": 0, "income": 30000},
            {"city": "Abuja", "age": 45, "approved": 1, "income": 80000},
            {"city": "Abuja", "age": 51, "approved": 1, "income": None},
        ]

    def test_where_and_select(self):
        result = run_query(self.rows, "SELECT city, age FROM data WHERE age >= 30 ORDER BY age DESC")
        self.assertEqual([row["age"] for row in result["results"]], [51, 45, 30])

    def test_group_having_aggregate(self):
        result = run_query(
            self.rows,
            "SELECT city, COUNT(*) AS n, AVG(approved) AS rate FROM data GROUP BY city HAVING COUNT(*) > 1 ORDER BY rate DESC",
        )
        self.assertEqual(result["results"][0]["city"], "Abuja")
        self.assertEqual(result["results"][0]["rate"], 1.0)

    def test_in_between_like_null(self):
        self.assertEqual(run_query(self.rows, "SELECT city FROM data WHERE city IN ('Lagos')")["result_rows"], 2)
        self.assertEqual(run_query(self.rows, "SELECT city FROM data WHERE age BETWEEN 25 AND 50")["result_rows"], 2)
        self.assertEqual(run_query(self.rows, "SELECT city FROM data WHERE city LIKE 'lag%'")["result_rows"], 2)
        self.assertEqual(run_query(self.rows, "SELECT city FROM data WHERE income IS NULL")["result_rows"], 1)
        self.assertEqual(run_query(self.rows, "SELECT city FROM data WHERE NOT city = 'Lagos' AND age > 40")["result_rows"], 2)

    def test_distinct_limit_star(self):
        result = run_query(self.rows, "SELECT DISTINCT city FROM data LIMIT 1")
        self.assertEqual(result["result_rows"], 1)
        self.assertEqual(run_query(self.rows, "SELECT * FROM data")["result_rows"], 4)

    def test_query_rejects_unsafe_or_unknown(self):
        with self.assertRaises(QueryError):
            run_query(self.rows, "SELECT city FROM data; DROP TABLE data")
        with self.assertRaises(QueryError):
            run_query(self.rows, "SELECT missing FROM data")
        with self.assertRaises(QueryError):
            parse_query("DELETE FROM data")

    def test_order_compare_type_mismatch_raises(self):
        with self.assertRaises(QueryError):
            run_query(self.rows, "SELECT city FROM data WHERE age > 'abc'")
        self.assertEqual(run_query(self.rows, "SELECT city FROM data WHERE age = '30'")["result_rows"], 1)

    def test_cohort_summary(self):
        result = cohort_summary(self.rows, "city", "approved")
        self.assertEqual(result["result_rows"], 2)


class RegistryTests(unittest.TestCase):
    def test_register_dedupe_leaderboard_compare(self):
        with tempfile.TemporaryDirectory() as folder:
            registry = Registry(Path(folder) / "registry.json")
            first = registry.register("run one", model_kind="logistic", metrics={"accuracy": 0.8, "ece": 0.05}, data_fingerprint="abc")
            again = registry.register("run one", model_kind="logistic", metrics={"accuracy": 0.8, "ece": 0.05}, data_fingerprint="abc")
            self.assertEqual(first["id"], again["id"])
            second = registry.register("run two", model_kind="knn", metrics={"accuracy": 0.75, "ece": 0.03}, data_fingerprint="abc")
            self.assertEqual(registry.best("accuracy")["id"], first["id"])
            self.assertEqual(registry.best("ece")["id"], second["id"])
            self.assertEqual(registry.leaderboard("accuracy")[0]["rank"], 1)
            compared = registry.compare(first["id"], second["id"])
            self.assertTrue(compared["same_data"])
            reloaded = Registry(Path(folder) / "registry.json")
            self.assertEqual(len(reloaded.list()), 2)
            self.assertTrue(reloaded.delete(second["id"]))

    def test_registry_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            registry = Registry(Path(folder) / "registry.json")
            with self.assertRaises(RegistryError):
                registry.register("", model_kind="logistic", metrics={"accuracy": 0.5})
            with self.assertRaises(RegistryError):
                registry.register("x", model_kind="logistic", metrics={"note": "text"})
            corrupt = Path(folder) / "corrupt.json"
            corrupt.write_text("{not json", encoding="utf-8")
            with self.assertRaises(RegistryError):
                Registry(corrupt)

    def test_compare_records_unknown_direction(self):
        left = {"id": "a", "name": "a", "model_kind": "x", "metrics": {"custom": 1.0}, "data_fingerprint": None}
        right = {"id": "b", "name": "b", "model_kind": "y", "metrics": {"custom": 2.0}, "data_fingerprint": None}
        self.assertEqual(compare_records(left, right)["metrics"][0]["winner"], "unknown")


class ReportAndCliTests(unittest.TestCase):
    def test_flatten_csv_html_escapes(self):
        payload = {"a": {"b": 1.5}, "title": "<script>alert(1)</script>"}
        self.assertEqual(flatten(payload)["a.b"], 1.5)
        self.assertIn("metric,value", to_csv_text(metrics_csv_rows(payload)))
        page = to_html_text(payload, title="Report <b>")
        self.assertNotIn("<script>alert", page)
        self.assertIn("&lt;script&gt;", page)
        self.assertIn("color-scheme: light", page)

    def test_report_bundle(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = write_report_bundle({"headline": {"accuracy": 0.9}}, folder, stem="evaluation")
            self.assertTrue(Path(paths["json"]).is_file())
            self.assertTrue(Path(paths["html"]).is_file())
            self.assertTrue(Path(paths["csv"]).is_file())

    def test_synthetic_deterministic_and_labelled(self):
        first = make_classification(50, seed=42)
        second = make_classification(50, seed=42)
        self.assertEqual(first, second)
        self.assertTrue(all(row["synthetic"] == 1 for row in first))
        self.assertTrue(all(row["synthetic"] == 1 for row in make_regression(50, seed=7)))

    def test_cli_demo_and_generate(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            output = Path(folder) / "synthetic.csv"
            self.assertEqual(run(["generate", str(output), "--rows", "60"]), 0)
            self.assertTrue(output.is_file())
            self.assertEqual(run(["profile", str(output), "--target", "approved"]), 0)
            self.assertEqual(
                run(["query", str(output), "SELECT region, COUNT(*) AS n FROM data GROUP BY region"]),
                0,
            )

    def test_cli_gate_failure_exit_code(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            output = Path(folder) / "synthetic.csv"
            run(["generate", str(output), "--rows", "200"])
            code = run([
                "evaluate", str(output), "--target", "approved",
                "--features", "age,income,utilisation",
                "--gate", "accuracy>=0.999",
            ])
            self.assertEqual(code, 3)

    def test_cli_bad_input_exit_code(self):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(run(["profile", "/tmp/forecastproof_missing_file.csv"]), 2)


if __name__ == "__main__":
    unittest.main()
