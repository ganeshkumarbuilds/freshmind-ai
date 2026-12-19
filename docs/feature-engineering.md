# Next-day observed-sales features

At local day close, score each previously observed store–product series for the next date. The label is fulfilled normalized sales in [06:00, 22:00). No ingestion timestamps or timezone are supplied. Historical replay assumes completed observations arrive by the next issue time. Actual late arrivals would require timestamped snapshots.

The builder verifies the pinned Phase 5 manifest, revision, scope, daily file digest, Arrow schema, row count and dates before reading daily outcome columns. Only the 42 dates from March 28 through May 8 are eligible. It projects the daily input once, indexes positions by local date, gathers a single date at a time and keeps at most 28 historical day frames. Forecasting occurs before ingesting that date. Historical predictors are the intersection of origin-known candidates with observed target keys. Labels and target-day exposure retain every accepted source day. May 9 candidates use the catalog through May 8. Historical gaps have no artificial zero labels.

## Feature interface

Select columns by the manifest's explicit `families["A"]` for the raw-history baseline or by its predictor list for the context-augmented matrix. Registry entries record exact source, calculation, support window, dtype, units, temporal availability and eligibility. Exclude the store and product identifiers, target date, forecast origin, history cutoff and latest eligible series observation from both matrices. Join labels and eligibility only by store, product and target date. The separate eligibility table carries flagged hours (0 fully unflagged, 1–15 partial, 16 fully flagged).

- Group A contains three exact-date sales lags with missing flags, mean, sample SD, count and missing days for each 7/28-day window, and target weekday, weekend, day of month and month. Monday is zero. Zero sales contribute to the mean. SD uses divisor n−1 and needs two observations. Means need one valid observation. Empty means and SDs are null. Counts remain zero where appropriate.
- Stockout context divides summed flagged hours by 16 times the number of known days. Unflagged-day fractions use known days as denominator. Previous-day exposure is null across gaps. Neither sales during flagged hours nor zero sales on unflagged hours changes flags.
- Discount, activity, historical holiday and four weather measurements have exact previous-day values, missing flags and seven-day available-case means. Weather uses publisher scales. Discounts above one remain intact. Target-day weather, realized promotions and holiday flags are unavailable at issue.
- Product, store and first-level category pools sum known daily sales and divide by observed series-day count over the prior seven calendar days. Each record contributes equally. Historical rows use their contemporaneous group. A candidate uses its latest known category. Unknown categories have zero support and null mean. The optional history column on the as-of interface supplies both series and pooled sales statistics independently of labels.

All intervals include target minus window through target minus one. For a continuously observed series first seen March 28, one-day lags, partial means and pooled values start March 29. Sample SD starts March 30. Seven- and fourteen-day lags start April 4 and April 11. A full 28-day interval starts April 25. Later entrants follow their own observation dates. Missing indicators and counts distinguish zero sales from unavailable dates. Provenance distinguishes first observations and gaps. The manifest reports historical support by date.

## Outputs and reproduction

The 57 predictors comprise 18 Group A columns, 12 stockout columns, nine historical promotion/holiday columns, 12 weather columns and six pooled columns. The following additional columns are ineligible for the predictor allowlist.

| Column | Role and source | Type and availability |
|---|---|---|
| `store_id`, `product_id` | Series key from the daily catalog | Integer identifiers, known at origin for candidates |
| `target_date` | Local calendar date being forecast | Timestamp at local midnight, known at issue |
| `forecast_origin_date`, `history_cutoff` | Previous calendar date and inclusive historical boundary | Timestamps at local midnight, known at issue |
| `latest_eligible_observation_date` | Most recent completed observation for this series by the cutoff | Timestamp at local midnight, known at issue |
| `observed_sales_window` | Separate label from the accepted daily observation | Float, normalized sales, available after target-day close |
| `stockout_hours_window` | Separate evaluation cohort metadata from the target day | Integer, flagged hours from 0 to 16, available after target-day close |

These fields are populated on their respective tables. Inference contains keys and timing metadata only alongside predictors. Observed labels and evaluation metadata are physically separate files.

From the repository root, run the following commands with the project environment.

```powershell
.\.venv\Scripts\python scripts/build_features.py --scope sample
.\.venv\Scripts\python scripts/build_features.py --scope development
.\.venv\Scripts\python scripts/report_features.py data/processed/features-v1/sample-9fbe511c90-e0be6aba4929 data/processed/features-v1/development-9fbe511c90-e0be6aba4929
.\.venv\Scripts\python -m pytest -m real_data tests/integration/test_feature_real_data.py
.\.venv\Scripts\python -m jupyter nbconvert --execute --to notebook --inplace notebooks/03_feature_engineering.ipynb
```

Under `data/processed/features-v1`, each versioned directory contains historical and inference Parquet tables, labels, eligibility, a registry and a manifest with resource measurements, physical checksums and logical fingerprints. A completed staging directory is renamed into place. Rebuilding an existing version checks its content. Feature schemas and pins apply to this development release. Scaling, encoding, imputation and future validation belong to later chronological folds.

[Measured execution and feature distributions](../reports/feature-engineering-report.md) · [Fold definitions](evaluation-strategy.md)

## Verification evidence

The starting commit was `92c5529` with 117 passing offline tests. The first temporal fixture failed at collection before the history implementation existed. It subsequently verified exact lags, unequal pooled contributions, gaps and origin-known membership. A sparse Parquet fixture also exposed an empty-partition schema mismatch. Publication now skips unobserved historical dates and emits a typed empty historical table for a single-observation-date input.

The final offline run passed 130 tests, with 96.03% statement, 87.98% branch and 94.21% combined coverage. The feature package covered every measured statement and branch. Synthetic runs independently changed source observations and repinned their checksums, verified stale and corrupted inputs, and injected publication failures. Two real-data tests reconcile both scopes with independently aggregated daily inputs and check historical key alignment across every published date. Older real-data tests that read raw data or an entire 90-day sample fall outside this phase's approved prefix.

Phase 7 consumes only the verified May 8 inference features and extends observed training sales through May 29 using an explicit date projection. Its four forecasts are emitted before each target day's label is revealed. See the [statistical-baseline protocol](statistical-baselines.md) and [measured evaluation](../reports/baseline-evaluation-report.md); these do not change the Phase 6 feature artifact or claim demand reconstruction.

