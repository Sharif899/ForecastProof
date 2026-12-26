# Security Policy

## Supported Version

Version 1.0.0 on the main branch receives security fixes.

## Reporting

Open a private security advisory on the GitHub repository, or open an issue
without sensitive detail and ask for a private channel. Please include the
input shape that triggers the problem and the command that was run. Never
paste real customer data, credentials or private keys into a report.

## Design Rules

1. ForecastProof runs locally and makes no network calls in the library or
   the web console.
2. Input files pass a size cap before parsing. Row and column caps stop
   memory exhaustion from a hostile file.
3. Cohort queries are parsed by a hand written grammar. Query text is never
   evaluated as code, and identifiers must exist in the data.
4. HTML reports escape every value, load no external asset and run no
   script. The console escapes group labels before rendering.
5. Report and registry writes are atomic, so a crash cannot leave a half
   written file that looks complete.
6. Synthetic demo data represents no real person and is labelled synthetic.
7. No secret is read from the environment and no credential is stored.

## Known Limits

1. The registry is a local JSON file without locking. Concurrent writers can
   overwrite each other, so use one writer process per registry.
2. Near duplicate leakage checks cap pairwise work and report the cap.
3. Fairness gaps are measurements for human review, not a legal or ethical
   verdict on a model.
