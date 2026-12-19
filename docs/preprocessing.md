# Phase 5: deterministic preprocessing

## Purpose and boundaries

The preprocessing package prepares the pinned FreshRetailNet-50K training
observations for later time-series work. It performs row-level validation,
daily summarization and bounded selling-hour expansion. It does **not** infer
hidden demand, impute values, fit encoders or scalers, create lags, train a
model, or read the publisher's evaluation file.

The default execution uses the first 42 dates only:
2024-03-28 through 2024-05-08. `sample` scope uses the existing 100 complete
seed-42 series; `development` scope uses all 50,000 series. The same
deterministic functions can be reused for later partitions in a later phase,
but the Phase 5 CLI deliberately rejects cutoffs after 2024-05-08.

## Provenance and safe publication

Before reading observations the package independently rechecks the pinned
training file's SHA-256, byte length, Parquet schema and row count; the current
training receipt; the Phase 3 manifest; the compressed sample checksum; and
the exact sample membership/date set. A prior "successful" manifest is not
accepted in place of hashing the current files. Only `train.parquet` or the
allowlisted sample is opened. Evaluation files are not passed to PyArrow.
Configured raw and interim roots must resolve under the workspace. The source
checksums are checked again before publication.

Processing uses `ParquetFile.iter_batches`, column projection and a default
10,000-row batch size. A temporary SQLite primary-key table detects duplicate
business keys across batches and supplies gap counts without storing all keys
as Python objects. Every occurrence of a duplicate key is quarantined, even
when the duplicate rows disagree. Missing calendar dates are counted and
never synthesized.

Each run is first written to a staging directory beneath the processed-data
root. Output schemas, row counts, date range, accepted/rejected accounting,
daily/hourly reconciliation and file checksums are verified before the
complete directory is atomically published. A failed run leaves an earlier
successful artifact untouched. Run paths include a deterministic
configuration and implementation fingerprint. Repeating an identical run
must produce the same daily, hourly and quarantine checksums; runtime
measurements are recorded separately and are not part of that data
fingerprint. The manifest also records a `logical_output_fingerprint`
derived from the verified source, cutoff, scope, schema, policy, and
implementation fingerprints. It excludes batch size, so equivalent logical
outputs share an identity even when Parquet row-group boundaries and physical
file checksums differ.

## Row policy

| Classification | Reason codes | Action |
| --- | --- | --- |
| Structural rejection | `INVALID_IDENTIFIER`, `INVALID_DATE`, `MISSING_SALES`, `NONFINITE_SALES`, `NEGATIVE_SALES`, `MALFORMED_HOURLY_ARRAY`, `MISSING_HOURLY_VALUE`, `INVALID_STOCKOUT_FLAG`, `MISSING_STOCKOUT_COUNT`, `INVALID_STOCKOUT_COUNT`, `STOCKOUT_COUNT_MISMATCH`, `SALES_TOTAL_MISMATCH`, `INVALID_CONTEXT_FLAG`, `INVALID_CONTEXT_VALUE`, `NONFINITE_VALUE`, `MISSING_REQUIRED_COLUMN`, `DUPLICATE_KEY` | Exclude from accepted tables; preserve the complete raw row and all applicable codes in local `quarantine.parquet`. |
| Preserved warning | `MISSING_CONTEXT`, `UNUSUAL_DISCOUNT_FACTOR`, `FLAGGED_HOUR_WITH_POSITIVE_SALES` | Keep the row and its values; add warning codes and explicit missing-context fields. |

Reason counts can overlap; rejected-row totals count unique rows. Warning
counts are per affected accepted row. Negative and nonfinite sales are not
silently repaired. Weather missingness remains null with a field-level marker.
No sale is changed to zero, and valid extreme values are not clipped.
Discount factors below zero or above one are preserved with a warning; an
above-one value does not establish a pricing mechanism. Holiday and activity
flags must be binary when present.

The raw arrays have 24 positions. Sales in hours with `1 = flagged stockout`
are retained. The publisher's daily stockout count is checked against the
sum of flags in indices `[6:22]`, and the 24-hour sales sum is reconciled to
the published daily total using absolute and relative tolerance `1e-6`.

## Processed data interface

All source identifiers remain integer labels, not ordinal quantities.
`local_date` is Arrow `date32`; no timezone is added. Normalized sales remain
float64 and are not rounded. All daily columns are required except discount,
holiday/activity flags and weather context; those nullable values are
preserved as null. Warning and missing-context lists are non-null and empty
when there is nothing to report.

### Daily schema (`schema_version=1.0`)

| Field | Arrow type | Nullable | Units/source and derivation | Available for |
| --- | --- | --- | --- | --- |
| `city_id` | int64 | no | Source city identifier | Catalog known at cutoff |
| `store_id` | int64 | no | Source store identifier; business key | Catalog known at cutoff |
| `product_id` | int64 | no | Source product identifier; business key | Catalog known at cutoff |
| `management_group_id` | int64 | no | Source top-level hierarchy identifier | Catalog known at cutoff |
| `first_category_id` | int64 | no | Source category hierarchy identifier | Catalog known at cutoff |
| `second_category_id` | int64 | no | Source category hierarchy identifier | Catalog known at cutoff |
| `third_category_id` | int64 | no | Source category hierarchy identifier | Catalog known at cutoff |
| `local_date` | date32 | no | Source local business date `dt`; no timezone inferred | Target calendar date |
| `source_sale_amount_24h` | double | no | Original normalized 24-hour daily sale value | Historical only, after day closes |
| `observed_sales_24h` | double | no | Sum of all 24 hourly source sales | Historical only, after day closes |
| `observed_sales_window` | double | no | Sum of source hourly sales at `[06:00,22:00)` | Historical only, after day closes |
| `stockout_hours_publisher` | int8 | no | Original publisher count, checked against flags | Historical only, after day closes |
| `stockout_hours_window` | int8 | no | Sum of binary stockout flags in the 16-hour window | Historical only, after day closes |
| `unflagged_hours_window` | int8 | no | `16 - stockout_hours_window` | Historical only, after day closes |
| `stockout_fraction_window` | double | no | Flagged count divided by 16 | Historical only, after day closes |
| `has_stockout` | bool | no | Whether the window has one or more flagged hours | Historical only, after day closes |
| `stockout_state` | string | no | `none`, `partial`, or `full` | Historical only, after day closes |
| `fully_unflagged_window` | bool | no | True when all 16 hours are unflagged | Historical only, after day closes |
| `fully_flagged_window` | bool | no | True when all 16 hours are flagged | Historical only, after day closes |
| `observed_sales_zero` | bool | no | True when the observed 16-hour sum is exactly zero | Historical only, after day closes |
| `positive_sales_flagged_hours` | int8 | no | Count of flagged window hours with positive observed sales | Historical only, after day closes |
| `zero_sales_unflagged_hours` | int8 | no | Count of unflagged window hours with zero observed sales | Historical only, after day closes |
| `discount` | double | yes | Original discount factor; no clipping or interpretation | Historical observation; future requires a dated plan |
| `holiday_flag` | int32 | yes | Original binary holiday flag | Dated calendar known by issue time |
| `activity_flag` | int32 | yes | Original binary activity flag | Historical; future requires a dated plan |
| `precpt` | double | yes | Original precipitation reading; units not inferred | Historical observation only |
| `avg_temperature` | double | yes | Original mean temperature; units not inferred | Historical observation only |
| `avg_humidity` | double | yes | Original mean humidity; scale not inferred | Historical observation only |
| `avg_wind_level` | double | yes | Original wind-level reading; units not inferred | Historical observation only |
| `missing_context` | bool | no | Whether one or more contextual fields were missing | Historical quality metadata |
| `missing_context_fields` | list\<string> | no | Names of missing context fields | Historical quality metadata |
| `warning_codes` | list\<string> | no | Stable non-rejecting row warnings | Historical quality metadata |
| `source_revision` | string | no | Pinned dataset revision | Provenance |
| `source_sha256` | string | no | SHA-256 of the full immutable training source | Provenance |
| `schema_version` | string | no | Daily schema version | Provenance |
| `policy_version` | string | no | Transformation policy version | Provenance |

Availability summaries describe a **completed historical day**. They are
not automatically valid predictors for that same day before it closes.
`observed_sales_window` means fulfilled, normalized sales; it is not
reconstructed demand.

### Hourly schema (`schema_version=1.0`)

| Field | Arrow type | Nullable | Meaning |
| --- | --- | --- | --- |
| `store_id` | int64 | no | Source store identifier |
| `product_id` | int64 | no | Source product identifier |
| `local_date` | date32 | no | Local business date |
| `hour` | int8 | no | Selling hour 6 through 21 |
| `observed_sales` | double | no | Original normalized sale in the hour, including flagged hours |
| `is_stockout` | int8 | no | `1 = flagged stockout`, `0 = unflagged` |

The raw input remains the source of all 24 hourly slots and the 24-hour
reconciliation. The processed hourly view materializes only the 16-hour
selling window. Its deterministic order is raw source order followed by
ascending hour within each source row. It does not duplicate daily context
columns. At the current sample size it contains 67,200 rows; the development
run writes the expanded rows in batches rather than constructing one
108-million-row pandas object.

Quarantine keeps the raw 19-column Arrow schema and appends a non-null
`reason_codes` list. Artifact files and manifests are local, ignored by Git.

## Chronological design

The proposed schedule is recorded in
[`configs/preprocessing.toml`](../configs/preprocessing.toml) and aligned
with [`evaluation-strategy.md`](evaluation-strategy.md):

| Training days | Dates | Proposed use |
| --- | --- | --- |
| 1–42 | 2024-03-28–2024-05-08 | Initial development history |
| 43–49 | 2024-05-09–2024-05-15 | Rolling validation block 1 |
| 50–56 | 2024-05-16–2024-05-22 | Rolling validation block 2 |
| 57–63 | 2024-05-23–2024-05-29 | Rolling validation block 3 |
| 64–70 | 2024-05-30–2024-06-05 | Proposed disjoint calibration block |
| 71–90 | 2024-06-06–2024-06-25 | Later training dates left unopened in Phase 5 |
| Publisher `eval` | 2024-06-26–2024-07-02 | Reserved final test; not opened in Phase 5 |

This is a proposed future evaluation allocation, not an experiment performed
by preprocessing. No statistics are fit using later dates. Phase 5 applies
only deterministic row checks, transformations and an explicit cutoff.

## Reproduction

From PowerShell at the repository root, using the existing environment:

```powershell
.\.venv\Scripts\python.exe scripts\preprocess_data.py --scope sample --cutoff 2024-05-08 --batch-size 10000
.\.venv\Scripts\python.exe scripts\preprocess_data.py --scope development --cutoff 2024-05-08 --batch-size 10000
.\.venv\Scripts\python.exe -m pytest --cov --cov-report=term-missing
.\.venv\Scripts\python.exe -m pytest -m real_data tests\integration\test_eda_pipeline.py tests\integration\test_preprocessing_real_data.py
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute notebooks\02_data_preprocessing.ipynb --inplace --ExecutePreprocessor.timeout=300
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\ruff.exe format --check .
.\.venv\Scripts\python.exe -m pip check
```

The complete 90-day sample-membership integration test is intentionally
omitted here while later training outcomes are reserved; it reads sample
dates beyond the Phase 7 cutoff. The dataset split integration test also
opens `eval.parquet` and must not be run during this phase.

The CLI allows `--output-dir` only within
`data/processed/freshretailnet-50k/`; its input paths are fixed by the verified
configuration and cannot point to evaluation data. Outputs live below
`data/processed/freshretailnet-50k/<revision>/schema-1.0/`. Each run directory
contains `daily.parquet`, `hourly.parquet`, `quarantine.parquet`, and
`preprocessing-manifest.json`.

## Future feature-engineering interface

Phase 6 may join by `(store_id, product_id, local_date)`, use exact calendar
dates for lags, and retain missing dates as unknown rather than zero. Any
future encoder, scaler, statistical imputer, anomaly threshold or
reconstruction model must be fitted on the appropriate earlier chronological
fold. Stockout and completed-day summaries must be shifted to a prediction
origin when their availability time requires it.
