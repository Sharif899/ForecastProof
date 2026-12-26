# ForecastProof

![ForecastProof cover](assets/cover.webp)

Model evaluation with proof, built on the Python standard library alone. ForecastProof profiles data, checks quality, hunts leakage, trains transparent models, measures classification and regression performance, tests calibration, slices, fairness gaps and drift, answers cohort questions, records experiments and exports reports a reviewer can open safely.

Every number in this repository was measured by running the code. Demo data is synthetic, labelled synthetic in every row, and generated from a fixed seed so any reader can reproduce the same result.

## Proof Table

| Claim | Measured proof |
| --- | --- |
| Production Python | 4559 lines across 17 modules in the forecastproof package |
| Web console | 553 lines across HTML, CSS and JavaScript in the docs folder |
| Tests | 67 unit tests, all passing with the standard library test runner |
| Demo classification accuracy | 0.7033 on 300 held out synthetic rows |
| Demo classification ROC AUC | 0.7760 on the same held out rows |
| Majority baseline accuracy | 0.5933, so the model beats the dumb baseline by 0.1100 |
| Demo regression R2 | 0.9399 on held out synthetic rows |
| Demo regression MAE | 11162.47 against a training mean baseline MAE of 45872.90 |
| Cross validation | Mean accuracy 0.7200 and mean ROC AUC 0.7720 across 5 folds |
| Leakage verdict on demo split | clean |
| Dependencies | None beyond Python 3.11 or newer |

Full measured output lives in [RESULTS.md](RESULTS.md).

## Quick Start

Run the synthetic demo end to end:

```bash
python3 -m forecastproof demo --rows 1200
```

Generate labelled synthetic data, then profile and evaluate it:

```bash
python3 -m forecastproof generate data.csv --rows 1200
python3 -m forecastproof profile data.csv --target approved --id-column customer_id
python3 -m forecastproof evaluate data.csv --target approved --id-column customer_id --slice-column region --out reports --gate "roc_auc>=0.7" --gate "ece<=0.1"
```

Ask an analyst style cohort question without a database:

```bash
python3 -m forecastproof query data.csv "SELECT region, COUNT(*) AS n, AVG(approved) AS rate FROM data GROUP BY region HAVING COUNT(*) > 50 ORDER BY rate DESC"
```

Check drift between two files and validate a schema:

```bash
python3 -m forecastproof drift reference.csv current.csv
python3 -m forecastproof schema data.csv examples/schema.json
```

Exit codes are stable for automation. Zero means success, two means a usage or data error, and three means a quality gate or schema check failed.

## What It Does

1. Dataset profiling with type inference, missing rates, unique rates, entropy, outliers, histograms, duplicate rows and correlations.
2. Data quality rules with pass, warn and fail severity plus a plain quality score.
3. Schema validation that lists every violation with its row index.
4. Stratified, time based and group based splits with deterministic seeds.
5. Leakage detection across exact overlap, feature overlap, identifier overlap, near duplicate vectors, target copies, suspicious feature names and time order.
6. Classification metrics from scratch, including confusion matrix, per class precision and recall, balanced accuracy, macro and weighted F1, Cohen kappa and Matthews correlation.
7. Probability metrics, including ROC AUC by ranks, average precision, log loss, Brier score, calibration bins, expected calibration error and a threshold sweep.
8. Regression metrics, including MAE, RMSE, R2, MAPE, symmetric MAPE, pinball loss and interval coverage.
9. Slice metrics and fairness gaps for demographic parity, equal opportunity and equalised odds, always with support counts and small slice flags.
10. Drift measurement with population stability index, Kolmogorov Smirnov, Jensen Shannon divergence, Wasserstein distance and mean shift.
11. Transparent models from scratch: logistic regression, ridge regression, Gaussian naive Bayes, k nearest neighbours and majority or mean baselines.
12. Stratified cross validation and permutation importance with repeat counts and spread.
13. A safe SQL style cohort query engine with WHERE, GROUP BY, HAVING, ORDER BY, LIMIT, IN, BETWEEN, LIKE and null checks. Query text is parsed by a hand written grammar and never evaluated as code.
14. An experiment registry with content fingerprints, deduplication, leaderboards and pairwise comparison.
15. Report export to JSON, CSV and a light standalone HTML page with escaped values, no scripts and no external assets.
16. A light web console in the docs folder that runs real checks in the browser with no upload.

## Architecture

| Module | Responsibility |
| --- | --- |
| dataset | CSV and JSON loading, profiling, quality rules, schema validation |
| stats | Quantiles, correlation, entropy, outliers, histograms |
| metrics | Classification, regression and calibration metrics |
| models | Feature encoding and transparent models |
| leakage | Splits and leakage detection |
| drift | PSI, KS, Jensen Shannon, Wasserstein and mean shift |
| slices | Slice metrics, fairness gaps and error analysis |
| importance | Permutation importance and partial dependence |
| query | Safe cohort query parser and executor |
| registry | Fingerprinted experiment records and comparison |
| report | JSON, CSV and HTML export |
| synthetic | Deterministic labelled synthetic data |
| pipeline | End to end evaluation and quality gates |
| cli | Command line interface with stable exit codes |

The pipeline is the senior path through the library. One call profiles the data, splits it, checks leakage, trains a model, scores it against a dumb baseline, checks slices and drift, runs cross validation and permutation importance, and returns one report object that every exporter can render.

## Web Console

Open `docs/index.html` locally or through GitHub Pages. Paste CSV with actual, prediction, probability and group columns, or load the synthetic sample. The console computes accuracy, balanced accuracy, precision, recall, F1, ROC AUC, Brier score, log loss, calibration bins, slice gaps and data quality entirely in the browser. Nothing is uploaded.

## Python Use

```python
from forecastproof import evaluate_classification, make_classification
from forecastproof.synthetic import CLASSIFICATION_FEATURES

rows = make_classification(1200, seed=42)
report = evaluate_classification(
    rows,
    features=CLASSIFICATION_FEATURES,
    target="approved",
    id_column="customer_id",
    slice_column="region",
)
print(report["headline"])
print(report["leakage"]["severity"])
```

## Role Relevance

This project demonstrates the daily craft behind Python machine learning engineering, data science analysis, model evaluation bench work and senior Python development: correct metric definitions, leakage awareness, calibration thinking, cohort analysis, experiment tracking, tested code and honest reporting of limits. It is an independent portfolio project by Sherif Olabode and claims no affiliation with any employer or assessment provider.

## Honest Limits

1. The built in models are transparent baselines and teaching grade implementations. They prove the evaluation path end to end and are not a replacement for a production training stack.
2. Classification pipeline support covers two classes. Metric functions cover multiclass labels, and probability metrics cover the binary case.
3. The registry is a local JSON file without locking. Use one writer process per registry.
4. Near duplicate leakage checks cap pairwise work and report the cap instead of hanging on huge data.
5. Fairness gaps are measurements for human review. A gap alone does not prove unfair treatment, and small groups carry wide uncertainty.
6. Drift thresholds follow common monitoring practice and are triage heuristics. The raw statistic always sits beside the label.
7. Synthetic demo numbers prove the code path on known signal. They say nothing about performance on any real dataset.

## Tests

```bash
python3 -m unittest discover -s tests -v
node --check docs/app.js
python3 -m forecastproof demo --rows 600
```

Continuous integration runs the same checks on Python 3.12.

## Security

See [SECURITY.md](SECURITY.md). In short: local only, capped inputs, parsed queries, escaped HTML, atomic writes and no stored secrets.

## Licence

MIT. Copyright 2026 Sherif Olabode. See [LICENSE](LICENSE).
