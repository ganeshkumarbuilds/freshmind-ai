# Phase 7: statistical sales baselines

## Purpose and scope

Phase 7 establishes simple, reproducible next-day predictors of observed
normalized fulfilled sales during `[06:00, 22:00)`. A sale observed during a
flagged stockout hour remains a sale; this task does not reconstruct missing
demand, train a machine-learning model, or estimate waste, inventory benefit,
or financial impact.

The source is the pinned FreshRetailNet-50K training release
`01a4be637d72261d180f14a96c3c1aec8c0c1e1e`. Candidate membership is known
through May 8, 2024. The three chronological validation folds cover May 9–15,
May 16–22, and May 23–29. No observations after May 29 enter validation.
`eval.parquet` is never opened. Full-file SHA-256 checks establish provenance
but do not expose later values to scoring.

The pipeline verifies Phase 5 data lineage and Phase 6 feature artifact
checksums and checks the first forecast date's feature parity against Phase 6
inference. For development, the outcome extension projects only business
keys, hourly sales, and hourly stock flags, and applies the May 9–29 date
predicate before creating validation labels. The replay emits all forecasts
for a date before revealing that date's labels; revealed observations may
enter only the next origin's history.

## Frozen baselines

The exact policy is stored in [`configs/baselines.toml`](../configs/baselines.toml).
The only allowed raw-history features are `sales_lag_1`, `sales_lag_7`,
`sales_mean_7`, and `sales_mean_28`.

| Model | Primary forecast |
| --- | --- |
| Persistence | Observed sales on the exact previous calendar date |
| Seasonal naive | Observed sales on the exact date seven days earlier |
| MA7 | Available-case mean over the previous seven calendar dates |
| MA28 | Available-case mean over the previous 28 calendar dates |

Missing dates are excluded from moving-average denominators and are never
imputed as zero. Each model uses an exact previous-day sales fallback when its
primary feature is missing, then the latest eligible observation; otherwise
the forecast is unavailable. Genuine zero sales remain eligible. The
manifest records primary support, full-window support, effective method, and
fallback reason for every forecast.

The candidate catalog is frozen through May 8 and includes every member on
every one of the 21 validation dates. Actual labels are used only after
forecasts for their date are emitted. The sample comprises 100 complete
historical series chosen by the pinned Phase 3 seed; it is a retrospective
development sample, not a representative sample of genuinely new retail
series.

## Scoring and comparisons

The primary comparison is on the strict common-target intersection: identical
store, product, and target-date keys with a finite prediction from every
method and an observed label. Errors are pooled through additive sums and
denominators rather than by averaging date-level percentages.

| Measure | Definition |
| --- | --- |
| MAE | Mean absolute prediction error in normalized units |
| RMSE | Square root of mean squared error |
| WAPE | `100 × sum(abs(error)) / sum(abs(actual))`; undefined for a zero denominator |
| MAPE | Mean absolute percentage error over nonzero actuals only |
| Bias | Mean of forecast minus actual; positive means overforecast |
| Coverage | Fraction of target keys with a finite prediction |
| Fallback rate | Fraction of target keys that use a fallback |

Zero-sales targets remain in MAE, RMSE, WAPE's numerator, and bias; they are
excluded only from MAPE's denominator and count is reported. Undefined
ratios remain null rather than adding an epsilon. Reports include
model-specific availability and exclusions as well as common-target
comparisons, fold metrics, stockout/zero-sales/calendar/volume/support
cohorts, paired daily differences, and additive sufficient statistics.

Target stockout groups use 0 flagged hours (unflagged), 1–15 (partial), and
16 (fully flagged) within the 16-hour selling window. They remain observed
fulfilled-sales outcomes. In particular, WAPE can be very large for the
fully flagged group because actual-volume denominators are small; this does
not quantify latent demand.

The configured tie-break selects the lowest pooled common-target WAPE, then
MAE, then frozen model order for descriptive reporting. A result on the
100-series sample is not a full-development selection and is not evidence of
universal model superiority.

## Artifacts and reproducibility

Each local run under `data/processed/baselines-v1/` contains:

| File | Contents |
| --- | --- |
| `membership.parquet` | Frozen store-product candidate catalog |
| `targets.parquet` | Expected candidate-date keys |
| `predictions.parquet` | Four model predictions and as-of metadata |
| `scoring.parquet` | Post-issue target labels and stockout metadata |
| `metrics.csv` | Pooled, cohort, fold, exclusion, and paired-date summaries |
| `frozen.toml` | Exact copy of the frozen configuration |
| `manifest.json` | Lineage, counts, checksums, logical fingerprints, resources, and environment |

The manifest distinguishes physical SHA-256 checksums from logical table
fingerprints. Physical checksums cover serialized output bytes; logical
fingerprints cover ordered table rows and are independent of Parquet row-group
boundaries. A repeat run verifies an existing artifact rather than silently
overwriting an inconsistent one. Results are staged and atomically published.
Run directories, manifests, intermediate artifacts, and generated figures
are ignored by Git.

From PowerShell at the repository root, using the existing `.venv`:

```powershell
.\.venv\Scripts\python.exe scripts\run_baselines.py --scope sample --batch-size 8192
.\.venv\Scripts\python.exe scripts\run_baselines.py --scope development --batch-size 8192
.\.venv\Scripts\python.exe scripts\report_baselines.py data\processed\baselines-v1\sample-dd7815cc2cfa-42af28941b1b-a53d9c61bde0-7afaee18f3a7-a82aa51aefb4 --development data\processed\baselines-v1\development-dd7815cc2cfa-42af28941b1b-6706832db892-18de3f9f9c39-fc58cc5ccf2c
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute notebooks\04_statistical_forecasting_baselines.ipynb --inplace --ExecutePreprocessor.timeout=300
.\.venv\Scripts\python.exe -m pytest --cov --cov-report=term-missing
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
.\.venv\Scripts\python.exe -m pip check
```

The notebook executes the sample run, checks artifact checksums and row
counts, plots a frozen series, and demonstrates that changing a target label
after the forecast does not change that forecast. This causal assertion is
also tested with independent synthetic fixtures.

## Measured status and limitations

The [baseline evaluation report](../reports/baseline-evaluation-report.md)
records measured coverage, test results, integration boundaries, sample
metrics, checksums, runtime, memory, and the full-development gate outcome.
The [executed sample notebook](../notebooks/04_statistical_forecasting_baselines.ipynb)
contains concise outputs from the verified sample run.

The full-development run is guarded by at least 2.5 GB available RAM and
3 GB free disk. An initial attempt stopped before input reads at
1,753,702,400 bytes available RAM and 16,247,336,960 bytes free disk. After a
later resource recheck, the run completed when its manifest recorded
3,519,561,728 bytes available RAM and 16,177,975,296 bytes free disk at
start. Runtime was 51.22 seconds and peak process RSS was 831,520,768 bytes.
The run published 50,000 series, 1,050,000 target keys, and 4,200,000
prediction rows; its independent real-data reconciliation passed. Full
metrics, checksums, and exact run details are in the measured report. Do not
lower the resource gate to force a run.

While the analysis boundary is in force, do not run the real-data dataset
split integration test, which opens `eval.parquet`, or the complete sample
membership test, which reads the 90-day sample beyond May 29. Safe sample
integrations and the separate Phase 6 development-prefix feature test (cutoff
May 8) are recorded in the measured report.
