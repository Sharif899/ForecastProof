"""ForecastProof. Model evaluation with proof, on the standard library.

Public surface is intentionally small. Import the pipeline for a full run,
or the metric, drift, leakage, query and registry modules for one job.
"""

from .dataset import load_dataset, profile_dataset, quality_checks, validate_schema
from .drift import drift_report, population_stability_index
from .errors import ForecastProofError
from .leakage import leakage_report, train_test_split
from .metrics import classification_report, probability_report, regression_report
from .pipeline import evaluate_classification, evaluate_gates, evaluate_regression
from .query import run_query
from .registry import Registry
from .synthetic import make_classification, make_regression

__version__ = "1.0.0"
__all__ = [
    "ForecastProofError",
    "Registry",
    "classification_report",
    "drift_report",
    "evaluate_classification",
    "evaluate_gates",
    "evaluate_regression",
    "leakage_report",
    "load_dataset",
    "make_classification",
    "make_regression",
    "population_stability_index",
    "probability_report",
    "profile_dataset",
    "quality_checks",
    "regression_report",
    "run_query",
    "train_test_split",
    "validate_schema",
]
