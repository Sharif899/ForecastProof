# Measured Results

Every number on this page came from running the code in this repository on 26 December 2026. Demo data is synthetic with a fixed seed, so the same commands reproduce the same numbers.

## Commands Run

```bash
python3 -m unittest discover -s tests
node --check docs/app.js
python3 -m forecastproof demo --rows 1200
```

## Test Result

67 unit tests ran and all passed. The suite covers metric definitions against hand computed values, dataset parsing and quality rules, split and leakage behaviour, drift statistics, model learning on known signal, the full classification and regression pipelines, cohort queries, the registry, report escaping, synthetic determinism and CLI exit codes.

## Line Counts

| Area | Lines |
| --- | --- |
| Production Python in the forecastproof package | 4559 |
| Web console HTML CSS and JavaScript | 553 |
| Tests, excluded from the production count | 598 |

## Synthetic Classification Demo

1200 synthetic rows, seed 42, stratified split with 300 held out rows, logistic regression.

| Metric | Value |
| --- | --- |
| Accuracy | 0.7033 |
| Balanced accuracy | 0.6881 |
| Macro F1 | 0.6896 |
| Weighted F1 | 0.7018 |
| ROC AUC | 0.7760 |
| Average precision | 0.6790 |
| Log loss | 0.5550 |
| Brier score | 0.1876 |
| Expected calibration error | 0.0484 |
| Maximum calibration error | 0.1470 |
| Majority baseline accuracy | 0.5933 |
| Data quality score | 76.0 with 6 warnings and 0 failures |
| Leakage verdict | clean |

Cross validation across 5 folds gave mean accuracy 0.7200 and mean ROC AUC 0.7720.

Permutation importance ranked utilisation first with a mean accuracy drop of 0.0544, then late payments at 0.0467, age at 0.0256, tenure months at 0.0189 and savings ratio at 0.0167. That ordering matches the known synthetic signal, which is the point of a labelled demo.

Slice fairness by region gave an accuracy gap of 0.0281, a demographic parity difference of 0.1654, a demographic parity ratio of 0.6545 and an equal opportunity difference of 0.1553. These are measurements on synthetic data for human review, not a verdict.

## Synthetic Regression Demo

900 synthetic rows, ridge regression, held out split.

| Metric | Value |
| --- | --- |
| R2 | 0.9399 |
| MAE | 11162.47 |
| RMSE | 14097.35 |
| Median absolute error | 9417.91 |
| MAPE | 0.0538 |
| Training mean baseline MAE | 45872.90 |
| Data quality score | 92.0 |

## Drift Demo

The drifted synthetic set shifts age, income and utilisation. The report flagged age as the worst column at moderate severity, with 8 columns stable and 1 column moderate across the 9 classification features.

## Second Review Record

Two free external tools reviewed excerpts of this code live, and every flag was verified against the source before any change was made.

Gemini, model gemini 3.5 flash lite, raised three findings:

1. Query order comparisons between numeric and non numeric values silently fell back to string comparison. Verified as real. Fixed so an order comparison across types raises a clear query error, with a regression test. Equality across numeric text still works.
2. Registry loading caught an overly broad exception and hid the underlying parse detail. Verified as partly real. The claim about swallowing keyboard interrupts was wrong, since those are not subclasses of Exception, but the lost detail was real. Fixed to catch only value and data errors and include the detail in the registry error.
3. Near duplicate rate was said to divide by the total test count. Verified as wrong against the source. The rate divides by fully checked rows and the cap is reported, so no change was made.

Groq, model openai gpt oss 120b, was also run live. The first call returned an empty reply. The second call raised findings that did not survive verification: it claimed a helper was undefined when the helper is defined in the same module and covered by passing tests, and it mixed up two different functions. A third call returned HTTP 429 rate limit, so Groq was stopped for this task with no further retry, exactly as the rate limit rule requires. No Groq finding was applied because none was verified as real.

Internal testing also caught two real bugs before the external review. An ORDER BY alias was rejected as an unknown column, and ridge regression diverged on unscaled raw features. Both were fixed properly, with internal feature scaling added to logistic and ridge regression, and both are covered by tests.

## What These Numbers Do Not Prove

Synthetic numbers prove the evaluation path works on known signal with known noise. They do not prove performance on real data, fairness for any real group, or readiness for production training at scale. The honest limits section in the README states the boundaries plainly.
