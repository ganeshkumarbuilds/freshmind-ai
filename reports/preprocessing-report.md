# Phase 5 preprocessing execution report

FreshRetailNet-50K, pinned revision `01a4be637d72261d180f14a96c3c1aec8c0c1e1e`.
This report includes only the approved development prefix and/or the 100-series seed-42 sample. No evaluation outcomes were accessed. It reports observed normalized sales; it does not estimate hidden demand, physical quantities, waste, or financial savings.

## Measured runs

### Development scope — 2024-03-28 to 2024-05-08

| Measure | Result |
| --- | ---: |
| Input rows | 2,100,000 |
| Accepted daily rows | 2,100,000 |
| Quarantined rows | 0 |
| Rows with one or more warnings | 166,557 |
| Distinct series | 50,000 |
| Duplicate keys / affected raw rows | 0 / 0 |
| Unfilled per-series calendar gaps | 0 |
| Missing panel dates (not synthesized) | 0 |
| Hourly selling-window rows | 33,600,000 |
| Runtime | 63.129 seconds |
| Peak process RSS | 259,936,256 bytes |
| Available RAM at start | 3,570,204,672 bytes |
| Input / output bytes | 106,436,287 / 31,716,885 |
| Temporary staged output bytes | 31,716,885 |
| Peak temporary disk footprint (outputs + key index) | 145,167,893 bytes |
| Compression | zstd level 6 |
| Daily / hourly / quarantine output rows | 2,100,000 / 33,600,000 / 0 |
| Daily / hourly / quarantine output bytes | 19,215,961 / 12,498,444 / 2,480 |
| Output SHA-256 | `e29380b8113d32e4feac95f6f3ed33bca3011e018ea4fb44c471c2134d882b48`, `a87a1259814265649f34de53ac863c0956d4a4e70ef679d86b002a7ea7247be4`, `fa2f42a3117f5c95f3577a67f07febf8a519344ef1b3ca4ebc8e39608a78185e` |

Warning counts (overlap is possible):

| Reason code | Affected accepted rows |
| --- | ---: |
| `FLAGGED_HOUR_WITH_POSITIVE_SALES` | 166,533 |
| `UNUSUAL_DISCOUNT_FACTOR` | 24 |

Quarantine reason counts (overlap is possible):

| Reason code | Affected quarantined rows |
| --- | ---: |
| `None` | 0 |

Missing context fields retained as null:

| Field | Missing values |
| --- | ---: |
| `None` | 0 |

Sales reconciliation:

- Daily source 24-hour total: 1919953.845000001369
- Derived 24-hour hourly sum: 1919953.845000001369
- Derived selling-window daily total: 1828279.045000000624
- Hourly stockout flags: 7,579,964
- Daily/hourly row counts and sales/flag reconciliation: True
- Preprocessing fingerprint: `1933b5f01ed1a1e3deec0023460bc5a565eb7b261380f3a51be2d78e66a724db`
- Logical output fingerprint: `22bf31026f132a6cc22db33e9a926d9b6a643ffc8b726e3dc3af3005a4ce2613`
- Artifact directory: `data/processed/freshretailnet-50k/01a4be637d72261d180f14a96c3c1aec8c0c1e1e/schema-1.0/development-2024-05-08-1933b5f01ed1a1e3`

### Sample scope — 2024-03-28 to 2024-05-08

| Measure | Result |
| --- | ---: |
| Input rows | 4,200 |
| Accepted daily rows | 4,200 |
| Quarantined rows | 0 |
| Rows with one or more warnings | 322 |
| Distinct series | 100 |
| Duplicate keys / affected raw rows | 0 / 0 |
| Unfilled per-series calendar gaps | 0 |
| Missing panel dates (not synthesized) | 0 |
| Hourly selling-window rows | 67,200 |
| Runtime | 1.021 seconds |
| Peak process RSS | 145,981,440 bytes |
| Available RAM at start | 3,563,175,936 bytes |
| Input / output bytes | 717,297 / 111,001 |
| Temporary staged output bytes | 111,001 |
| Peak temporary disk footprint (outputs + key index) | 340,377 bytes |
| Compression | zstd level 6 |
| Daily / hourly / quarantine output rows | 4,200 / 67,200 / 0 |
| Daily / hourly / quarantine output bytes | 80,628 / 27,893 / 2,480 |
| Output SHA-256 | `4be5909fd95765a8e5530a9665092147b9fd74651dc378a957db7689557b8e5e`, `c231548ce894855a5e637df49f2833bef7b943bf9b5fefa65b9183dee3eac4d3`, `fa2f42a3117f5c95f3577a67f07febf8a519344ef1b3ca4ebc8e39608a78185e` |

Warning counts (overlap is possible):

| Reason code | Affected accepted rows |
| --- | ---: |
| `FLAGGED_HOUR_WITH_POSITIVE_SALES` | 322 |

Quarantine reason counts (overlap is possible):

| Reason code | Affected quarantined rows |
| --- | ---: |
| `None` | 0 |

Missing context fields retained as null:

| Field | Missing values |
| --- | ---: |
| `None` | 0 |

Sales reconciliation:

- Daily source 24-hour total: 4216.310000000000
- Derived 24-hour hourly sum: 4216.310000000000
- Derived selling-window daily total: 4011.410000000000
- Hourly stockout flags: 14,821
- Daily/hourly row counts and sales/flag reconciliation: True
- Preprocessing fingerprint: `0ebcae7cc9bc536c5340d3cc4f00d79c01a162aca0c269c9b2c4f6d2771ea3a2`
- Logical output fingerprint: `25a16b30ce164f9b73db06ceb90862df1f8ca112b390c75816a979e1692fff0a`
- Artifact directory: `data/processed/freshretailnet-50k/01a4be637d72261d180f14a96c3c1aec8c0c1e1e/schema-1.0/sample-2024-05-08-0ebcae7cc9bc536c`


## Policy and limitations

- Rejected observations remain available in each local `quarantine.parquet`, with raw source fields and all applicable reason codes.
- Missing context is retained as null and identified by field. No imputation, clipping, winsorization, or target reconstruction is performed.
- Flagged-hour sales are preserved exactly. Stockout summaries describe completed days and are not same-day pre-close predictors.
- Calendar gaps are counted and never filled with zero-sales rows.
- Validation/calibration outcomes after the 42-day development cutoff are not read by this phase.
## Phase 5.1 quality hardening

### Coverage diagnosis and outcome

The Phase 4.1 report showed 89.92% combined coverage. After Phase 5 added
preprocessing modules, the first Phase 5 offline run reported 72% combined
coverage. This was primarily a scope/denominator change, not a regression in
earlier modules: the offline marker excludes real-data tests, while the new
loader, high-level pipeline, and report generator initially had 15%, 41%, and
0% coverage, respectively. Their production statements and branches were
included in the overall total without corresponding offline tests.

The preserved Phase 5 baseline output recorded 1,527 statements, 364 missed,
434 branches, and 57 partial branches. That gives 1,163/1,527 = 76.16%
statement coverage. Its combined value was printed as 72%; the original
unrounded combined and separate branch percentages were not retained, so
they are not inferred here.

Final offline coverage (`pytest --cov --cov-report=term-missing`):

| Scope | Statements | Branches | Combined |
| --- | ---: | ---: | ---: |
| Entire `freshmind` package | 95.45% (1,467/1,537) | 85.84% (376/438) | 93.32% (coverage.py reports 93%) |
| Preprocessing package | 99.02% (606/612) | 95.28% (202/212) | 98.06% |

| Preprocessing module | Phase 5 baseline combined | Phase 5.1 combined |
| --- | ---: | ---: |
| `loading.py` | 15% | 100% |
| `pipeline.py` | 41% | 96% |
| `quality.py` | 79% | 100% |
| `reporting.py` | 0% | 99% |
| `rules.py` | 83% | 100% |
| `schema.py` | 92% | 100% |
| `transforms.py` | 84% | 100% |
| `__init__.py` | 100% | 100% |

The branch-enabled offline run completed with 117 passed and 4 real-data
tests deselected. The configured overall combined, statement, branch, and
preprocessing-package targets are met. Ten preprocessing branch edges remain
uncovered in defensive/error alternatives in the high-level pipeline and
report selection; critical row rules, input allowlisting, quality checks, and
transformations have 100% statement and branch coverage.

### Hardening tests and corrections

Added synthetic-Parquet tests for provenance/checksum/schema failures,
complete sample membership, root-path escape prevention, malformed and
non-finite row values, invalid dates and flags, all stockout states, inclusive
06:00–22:00 window boundaries, flagged-hour sales preservation, above-one
discount retention, duplicates across batches, cutoff isolation, logical
fingerprint stability across batch sizes, manifest/output checksums, corrupt
artifacts, interrupted publication, stage cleanup, and report regeneration.

The tests found and corrected a path-validation defect: configured roots were
only checked relative to themselves, which did not prevent a `../` root from
escaping the workspace. Both configured roots and their revision subpaths
are now confined to the resolved workspace. Report generation now creates its
parent directory and preserves the Phase 5.1 verification section on reruns.

They also exposed a tautological sales reconciliation: the hourly total was
being incremented from the daily metric instead of the emitted hourly table.
The vectorized and fallback paths now sum the actual hourly output, and a
fault-injection regression verifies both paths reject altered hourly sales.

The manifest now separates physical Parquet SHA-256 values from a logical
output fingerprint. The logical fingerprint excludes batch size, while
binding the verified source, cutoff, scope, schema, policy, and implementation;
physical file checksums remain recorded and checked exactly. Synthetic runs
with different batch sizes produced equal logical tables and logical
fingerprints, while physical file checksums correctly reflected different
Parquet row-group boundaries.

### Training-only verification and readiness

- Final sample reruns produced the same artifact path and daily, hourly, and
  quarantine SHA-256 values.
- Final development run: 2,100,000 unique daily keys, 33,600,000 hourly rows,
  0 quarantined rows, dates 2024-03-28 through 2024-05-08, and zero duplicate
  keys or calendar gaps.
- Independent streaming verification matched all artifact schemas, manifest
  row counts, source/output checksums, daily/hourly sales reconciliation,
  hourly selling-window boundaries, ordering, and stockout totals.
- Both daily and hourly selling-window stockout flags total 7,579,964.
  There are 206,403 individual flagged hours with positive sales; the
  `FLAGGED_HOUR_WITH_POSITIVE_SALES` warning affects 166,533 daily rows.
  The separate above-one discount warning affects 24 daily rows. Total
  warning-affected daily rows: 166,557.
- Training-only acquisition/sample-membership, EDA, and preprocessing
  integration tests: 3 passed. The dataset split integration test that opens
  evaluation data was intentionally not run.
- Fresh-kernel notebook execution: 8/8 code cells completed without errors;
  outputs report 4,200 daily rows, 67,200 hourly rows, and 14,821 sample
  selling-window stockout flags.
- Development runtime: 63.129 seconds; peak process RSS 259,936,256 bytes;
  available RAM at start 3,570,204,672 bytes; peak staged disk footprint
  145,167,893 bytes. Sample runtime: 1.021 seconds; peak process RSS
  145,981,440 bytes.

No evaluation file or outcome was opened, no model or forecast feature was
created, and no Phase 6 work was started. Phase 5 is ready for downstream
feature engineering under the documented temporal safeguards; it does not
reconstruct demand or claim physical sales quantities.

### Reproduction

From PowerShell at the repository root with the existing `.venv`:

```powershell
.\.venv\Scripts\python.exe scripts\preprocess_data.py --scope sample --cutoff 2024-05-08 --batch-size 10000
.\.venv\Scripts\python.exe scripts\preprocess_data.py --scope development --cutoff 2024-05-08 --batch-size 10000
.\.venv\Scripts\python.exe -m pytest --cov --cov-report=term-missing
.\.venv\Scripts\python.exe -m pytest -m real_data tests\integration\test_dataset_pipeline.py::test_real_sample_membership_and_dates tests\integration\test_eda_pipeline.py tests\integration\test_preprocessing_real_data.py
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute notebooks\02_data_preprocessing.ipynb --inplace --ExecutePreprocessor.timeout=300
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\ruff.exe format --check .
.\.venv\Scripts\python.exe -m pip check
```



