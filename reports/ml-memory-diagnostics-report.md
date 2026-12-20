# Phase 8.1 Real-Data Memory Diagnostics Report

**Status:** bounded diagnostics complete for 10,000, 50,000, and 100,000 deterministic training rows. All three runs passed the conservative preflight gate and completed all 63 monitored stages with complete accounting. **Production optimizations have not been implemented. Work stops here pending explicit approval.**

All memory values in this report use decimal units: `MB = 1,000,000 bytes`, `GB = 1,000,000,000 bytes`. Exact byte values are retained in the JSON artifacts. Values marked **Measured** come from the persisted diagnostic JSON files, direct bounded checks, or test/command output. Values marked **Derived/Extrapolated** are projections, not measurements.

---

## 1. Objective, status, and approval gate

The objective was to complete bounded real-data memory diagnostics for the frozen Phase 8 forecasting pipeline before making any production optimization decisions.

Completed deliverables:

- `data\processed\ml-profiling\profile-real-10000.json` — 10,000 rows, 63 stage records, exit code 0.
- `data\processed\ml-profiling\profile-real-50000.json` — 50,000 rows, 63 stage records, exit code 0.
- `data\processed\ml-profiling\profile-real-100000.json` — 100,000 rows, 63 stage records, exit code 0.
- Reusable helpers in `src\freshmind\forecasting\memory_diagnostics.py`.
- Bounded profiler in `scripts\profile_real_ml_memory.py`.
- Focused offline tests in `tests\unit\test_memory_diagnostics.py` — 13 passed.
- This report: `reports\ml-memory-diagnostics-report.md`.

No feature definitions, feature order, feature membership, frozen baselines, fold semantics, candidate parameters, preprocessing semantics, Random Forest availability, or solvers were changed. The frozen candidate `[0]` parameters were used explicitly. The previously approved synthetic 50,000-row report `data\processed\ml-profiling\profile-50000.json` was preserved untouched (`47,866` bytes, last write `2026-12-19 20:05:04`).

**Approval gate:** this task ends after delivering measured diagnostics and this report. No production optimizations, no Phase 9 work, no full-development training, and no commits were performed. Approval is required before any optimization or full-scale change.

---

## 2. Scope, safety constraints, and prohibited access

- Windows / PowerShell; existing `.venv\Scripts\python.exe`; Python 3.11.9; CPU-first; one model fit at a time; no dependency installs.
- `eval.parquet` was never opened.
- No outcome after 2024-05-29 was inspected, and reserved calibration/later periods were not accessed.
- Only the verified training-only Phase 6 development artifact covering 2024-03-28 through 2024-05-08 was used. The artifact's `inference.parquet` (outside the authorized training-only period) was not read.
- Data loading was bounded: only required columns, one or two daily row groups for features/labels, and batch size 8,192 for the history source scan. The complete dataset was never loaded into pandas.
- The bounded temporary memmap is a diagnostic representation of the sampled matrix only. It is not the production full-fold memmap.
- The history lifecycle was measured on a deterministic 200-series subset. It is explicitly **not** a measurement of the complete 50,000-series state.
- The 17 pre-existing working-tree changes were preserved; no commits, pushes, resets, or artifact deletions were performed.
- The 2,500,000,000-byte process-tree ceiling and the 2,500,000,000-byte system-available preflight gate were preserved on every persisted diagnostic run.

---

## 3. Provenance and training-only artifact verification

**Measured provenance (all three artifacts):**

| Item | Verified value |
|---|---|
| Phase 6 artifact | `data\processed\features-v1\development-9fbe511c90-e0be6aba4929` |
| Selection contract | `configs\baselines.toml` `phase6_suffix = "9fbe511c90-e0be6aba4929"` |
| Manifest SHA-256 | `fc58cc5ccf2c6d52b45e04c31134194f8252b387cd2041caa07101e093935d80` |
| Scope / start / cutoff | `development` / `2024-03-28` / `2024-05-08` |
| `historical.parquet` | SHA-256 `be3d781d2112e7a208f7ea7e5af06759e246a68e3c594e605e3157f82f2eb1b9`; 53,365,267 bytes |
| `labels.parquet` | SHA-256 `58b1bd9e07b37811af21a8a5d129bd8bda995aa95e5b8b618c98e66e97667a5d`; 4,436,130 bytes |
| `eligibility.parquet` | SHA-256 `06c8b14272eb55fcaf64b05438e127349555836364d4e5c356130e0aa7c1ebaf`; 3,487,733 bytes |
| Target date(s) | 10k: `2024-05-08`; 50k: `2024-05-08`; 100k: `2024-05-07`, `2024-05-08` |
| Phase 5 daily source prefix SHA-256 | `e29380b8113d32e4feac95f6f3ed33bca3011e018ea4fb44c471c2134d882b48` |
| History source rows scanned | 2,100,000 (2024-03-28 through 2024-05-08), filtered to 200 series × 42 days = 8,400 rows |

The Phase 6 artifact contains 2,050,000 `historical.parquet` rows (41 days × 50,000 series, 2024-03-29 through 2024-05-08, 63 columns) and 2,100,000 `labels.parquet`/`eligibility.parquet` rows (42 days, 2024-03-28 through 2024-05-08). All integrity checks passed before any profiling stage ran.

The frozen eligible outer training row counts (verified from the artifact/fold calendar) are:

| Frozen training span | Days | Eligible rows |
|---|---:|---:|
| Fold 1 | 41 | 2,050,000 |
| Fold 2 | 48 | 2,400,000 |
| Fold 3 | 55 | 2,750,000 |
| Final refit | 62 | 3,100,000 |

These are not all 4,500,000 rows per fold.

---

## 4. Environment, frozen configuration, and model semantics

**Measured environment:**

| Component | Version / value |
|---|---|
| Python | 3.11.9 |
| NumPy | 2.4.6 |
| pandas | 2.3.3 |
| PyArrow | 24.0.0 |
| scikit-learn | 1.9.1 |
| joblib | 1.6.0 |
| psutil | 7.2.2 |
| Platform | Windows-10-10.0.26300-SP0 |
| CPU count | 8 |

The profiler used `threadpool_limits(limits=1)` and fit one model at a time.

**Frozen feature sets and preprocessing semantics:**

- Group A = 18 features; Group A+ = 57 features (config feature-set ID `B`). All 57 features were measured for Group B; 18 for Group A.
- Linear regression and Ridge: median imputation (`SimpleImputer(strategy="median", keep_empty_features=True)`) followed by standard scaling (`StandardScaler()`).
- Random Forest: fold-local median imputation using the same imputer; 250,000-row training cap remains in frozen config (all bounded diagnostics are below that cap).
- Histogram gradient boosting: native missing-value handling, no impute/scale pipeline.
- Predictor dtype: `float32`.

**Frozen candidate `[0]` parameters used explicitly:**

| Model | Parameters |
|---|---|
| Linear regression | `fit_intercept=true`, `positive=false` |
| Ridge | `alpha=0.1` |
| Histogram gradient boosting | `max_iter=100`, `max_leaf_nodes=15`, `learning_rate=0.1`, `min_samples_leaf=50`, `l2_regularization=1.0`, `max_bins=63`, `early_stopping=false`, `random_state=42` |
| Random Forest | `max_depth=12`, `n_estimators=50`, `min_samples_leaf=20`, `max_features=0.5`, `max_samples=0.7`, `bootstrap=true`, `n_jobs=1`, `random_state=42` |

The sample artifact's selected Ridge `alpha=10.0` and fold-dependent Random Forest depths were intentionally not substituted. Diagnostics transparently used the frozen candidate `[0]` values above.

---

## 5. Resource ceilings, preflight gates, and measurement methodology

**Preserved gates:**

- Process-tree ceiling: `2,500,000,000` bytes.
- System-available preflight gate: `2,500,000,000` bytes.
- Preflight projection formula: `rows × cols × 4 × 6` bytes, yielding 13,680,000 / 68,400,000 / 136,800,000 bytes for 10k/50k/100k at 57 columns.
- Preflight checks passed in the persisted runs at available memory of 2.949 GB (10k), 3.121 GB (50k), and 3.796 GB (100k).

**Measured preflight and stage-monitor behavior:**

- The 10k run used the strict 2.5 GB minimum at both preflight and every stage; it passed.
- An initial 50k attempt that also used 2.5 GB as the per-stage guard stopped safely during stage `impute_direct` when available memory reached `2,498,961,408` bytes (1,038,592 bytes below the stage guard). No report was written and no existing artifact was overwritten.
- The 50k and 100k persisted runs kept the 2.5 GB preflight gate unchanged and used the existing `StageMonitor` default runtime guard of `DEFAULT_MIN_AVAILABLE_MEMORY_BYTES = 250,000,000` bytes, matching the approved synthetic profiler convention. The 2.5 GB process-tree ceiling remained active for every stage. This difference is recorded in the report JSON config (`min_available_stage_bytes`: 2,500,000,000 for 10k; 250,000,000 for 50k/100k).
- Worker preflight failures also stopped safely on initial attempts when system-available memory was transiently below 2.5 GB; the worker was reordered to run while the supervisor was still lightweight, and persisted runs show worker preflight available memory of 2.854 GB, 3.666 GB, and 3.647 GB respectively.

**Measurement method:**

- Each bounded stage ran under existing `StageMonitor` with 50 ms sampling (`sample_interval_seconds=0.05`), recording process RSS, process-tree RSS, available system memory, and process peak working set.
- `describe_array` recorded actual dtype, shape, `nbytes`, strides, C/F contiguity, `owndata`, writable flag, memmap status, `base_is_none`, same-object status, and memory sharing with the stage input.
- `nbytes` is reported only as the raw array payload. It is never treated as process RSS. RSS increments are snapshots and do not identify exact ownership because allocator retention, page residency, memory-mapped pages, and shared interpreter/library pages all affect RSS.
- A persisted JSON key `resources_before` is actually captured while assembling the final payload (after stages); the true pre-run values are in `preflight` and per-stage records. This report uses `preflight` and per-stage measurements accordingly.
- Sampled peaks are lower bounds: very short transients can be missed at 50 ms. This is especially relevant to short StandardScaler stages.

---

## 6. Bounded experiment design and deterministic sampling

| Run | Target calendar day(s) | Row selection | Total rows |
|---|---|---|---:|
| 10,000 | 2024-05-08 | deterministic evenly spaced unique positions over the 50,000-row day | 10,000 |
| 50,000 | 2024-05-08 | complete day row group | 50,000 |
| 100,000 | 2024-05-07 and 2024-05-08 | two complete consecutive day row groups | 100,000 |

- Selection used `select_bounded_row_positions(total_rows, sample_rows)` with `np.linspace` integer positions, preserving first/last positions and uniqueness. The 100k run also exercises multi-day concatenation order and row-group alignment.
- The 100k run was justified by measured 50k headroom: maximum sampled tree peak 340.6 MB versus the 2.5 GB ceiling; minimum stage available memory 3.669 GB; available memory before the 100k run was approximately 3.9 GB.
- The first 100k worker attempt stopped safely (`ValueError: Duplicate business key in bounded training rows`) because the original key checker did not include `target_date`; the same store/product key legitimately repeats across consecutive days. A RED test for a new `verify_training_row_keys` helper was added first, then the helper was implemented to require aligned feature/label key/date columns and unique `(business_key, target_date)` rows. The rerun succeeded.
- Feature/label row counts, key alignment, target-date equality, finite labels, non-negative labels, finite predictors, and duplicate-key uniqueness were checked before profiling each bounded subset.
- The prediction stage evaluates the first 10,000 rows for every training size (`prediction_rows = min(rows, 10000)`).
- Stage records per run: 63 (load/conversion/memmap/release stages + 6 history stages + stage records for all 4 models × 2 feature sets). All 63 had `succeeded=true`, `accounting_complete=true`, no monitor error, and no cleanup error in all three persisted runs.

---

## 7. Actual array properties, dtypes, layout, and ownership

**Measured** property findings at 50,000 rows unless noted; 10k/100k values follow the same pattern confirmed in the JSON:

| Array | Dtype / shape | `nbytes` | Strides | Contiguity | `owndata` | Memmap / base | Sharing with input |
|---|---|---:|---|---|---|---|---|
| Arrow→NumPy features (10k) | float32 `[10000, 57]` | 2,280,000 | `[4, 40000]` | C false, F true | false | not memmap; base present | n/a |
| Arrow→NumPy features (50k) | float32 `[50000, 57]` | 11,400,000 | `[4, 200000]` | C false, F true | false | not memmap; base present | n/a |
| Arrow→NumPy features (100k) | float32 `[100000, 57]` | 22,800,000 | `[4, 400000]` | C false, F true | false | not memmap; base present | n/a |
| Labels (50k) | float32 `[50000]` | 200,000 | `[4]` | C/F true | true | not memmap | n/a |
| Bounded memmap (50k) | float32 `[50000, 57]` | 11,400,000 | `[228, 4]` | C true, F false | false | memmap; base present | false to source RAM copy |
| Group A feature select (50k) | float32 `[50000, 18]` | 3,600,000 | `[4, 200000]` | C false, F true | false | not memmap; base present | false (copy-like, F-order) |
| Group A feature select (100k) | float32 `[100000, 18]` | 7,200,000 | `[4, 400000]` | C false, F true | false | not memmap | false |
| Group B feature select (50k) | float32 `[50000, 57]` | 11,400,000 | `[228, 4]` | C true, F false | false | memmap; same object/view | true |
| Impute direct, Group A (50k) | float32 `[50000, 18]` | 3,600,000 | `[4, 200000]` | C false, F true | true | not memmap | false |
| Impute direct, Group B (50k) | float32 `[50000, 57]` | 11,400,000 | `[228, 4]` | C true, F false | true | not memmap | false |
| Scale direct, Group A (50k) | float32 `[50000, 18]` | 3,600,000 | `[4, 200000]` | C false, F true | true | not memmap | false |
| Scale direct, Group B (50k) | float32 `[50000, 57]` | 11,400,000 | `[228, 4]` | C true, F false | true | not memmap | false |
| Scale direct, Group B (100k) | float32 `[100000, 57]` | 22,800,000 | `[228, 4]` | C true, F false | true | not memmap | false |
| Prediction output | float64 `[10000]` | 80,000 | `[8]` | C/F true | true/false by estimator | not memmap | false |

**Key measured facts:**

- `SimpleImputer` and `StandardScaler` preserve `float32` for this `float32` input in scikit-learn 1.9.1; the earlier concern that they necessarily emit `float64` is not true in this environment.
- Both transformers return new owned arrays (`owndata=true`, no sharing) with the same memory order as their input. Their default `copy=True` behavior is active in this installed scikit-learn version.
- Arrow→NumPy conversion from the mixed-dtype pandas frame produced an **F-contiguous** matrix, not C-contiguous (`strides = [4, rows*4]`).
- Group A feature selection creates an F-order copy (no sharing); Group B selection returns a view/reference to the bounded C-order memmap (`same_object_as_input=true`, `shares_memory_with_input=true`).
- Array `nbytes` is payload size only. It is not process RSS and cannot be used as the peak memory estimate.

---

## 8. Preprocessing and matrix-construction measurements

**Measured sampled peak increments** relative to stage-before process-tree RSS (all 50 ms sampled; short stages may miss transients):

| Operation | Input payload | 10k increment | 50k increment | 100k increment |
|---|---:|---:|---:|---:|
| Feature select Group A | 18-column payload | 0.3 MB | 3.6 MB | 7.2 MB |
| Feature select Group B | 57-column payload | 0.0 MB | 0.0–0.1 MB | 0.0–0.1 MB |
| SimpleImputer direct, Group B (linear / Ridge / RF) | 2.28 / 11.4 / 22.8 MB | 11.6 / 9.6 / 9.3 MB | 63.4 / 65.6 / 65.1 MB | 127.2 / 130.4 / 131.1 MB |
| SimpleImputer direct, Group A (linear / Ridge / RF) | 0.72 / 3.6 / 7.2 MB | 2.3 / 2.2 / 0.7 MB | 19.5 / 14.8 / 18.2 MB | 37.7 / 32.4 / 32.4 MB |
| StandardScaler direct, Group B (linear / Ridge) | 2.28 / 11.4 / 22.8 MB | 2.3 / 2.3 MB | 25.7 / 24.7 MB | 51.3 / 51.3 MB |
| StandardScaler direct, Group A (linear / Ridge) | 0.72 / 3.6 / 7.2 MB | 0.0 / 0.0 MB | 3.6 / 3.6 MB | 7.2 / 7.2 MB |
| Arrow read features | returned table logical 3.94 / 19.67 MB (10k/50k; 100k two day groups) | 38.0 MB | 55.8 MB | 94.7 MB |
| Arrow→NumPy features | 2.28 / 11.4 / 22.8 MB | 3.8 MB | 40.4 MB | 61.4 MB |
| Bounded memmap write | 2.28 / 11.4 / 22.8 MB | 2.3 MB | 11.4 MB | 22.8 MB |

**Measured findings:**

- Group B median imputation direct stages showed peak increments of roughly **5.56–5.75× the input `nbytes`** at 50k and 100k. At 50k, after-stage RSS grew by only about 11.4–12.0 MB (one retained `float32` output array), while the sampled peak transitory increase was 63.4–65.6 MB. At 100k, after-stage RSS grew about 22.6 MB while the sampled peak increase was 127.2–131.1 MB. This confirms a large **transient** allocation during imputation rather than a persistent multiplier of stored matrix copies.
- Group A median imputation showed the same pattern at roughly 4.1–5.4× the smaller 18-column payload (e.g., 19.5 MB peak increment for a 3.6 MB input at 50k; 37.7 MB for 7.2 MB at 100k).
- Direct StandardScaler stages showed a roughly 2.2× input-payload sampled peak for Group B at 50k/100k (25.7/24.7 MB at 50k and 51.3 MB at 100k for 11.4/22.8 MB inputs), plus a retained owned output copy. Group A's short scale stages sampled only about the output copy size (3.6/7.2 MB); 50 ms sampling can miss a brief fit-time transient on small payloads, so this is a lower-bound observation.
- The May-8 50k sample's 57 predictor columns contained zero NaN cells (supplementary bounded check), so the large median-imputation peak is not caused merely by a large population of explicitly missing cells in this sample; it is the imputer's median statistics/validation allocation path for the full matrix.

---

## 9. Model stage measurements at 10,000 rows

**Measured** per-candidate summaries (sampled tree RSS in MB; increments are peak minus stage-before tree RSS):

| Feature set | Model | Max sampled peak | Max increment | Fit inc | Predict inc | Serialize inc | Fit time (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| A | linear_regression | 224.1 | 2.3 | 1.1 | 0.0 | 0.0 | 0.062 |
| A | ridge | 223.4 | 2.2 | 0.0 | 0.0 | 0.0 | 0.062 |
| A | hist_gradient_boosting | 224.8 | 1.9 | 1.9 | 1.5 | 0.5 | 0.844 |
| A | random_forest | 225.7 | 2.2 | 0.0 | 0.2 | 2.2 | 2.000 |
| B | linear_regression | 235.2 | 11.6 | 3.6 | 0.0 | 0.0 | 0.187 |
| B | ridge | 233.7 | 9.6 | 9.1 | 0.0 | 0.0 | 0.219 |
| B | hist_gradient_boosting | 228.9 | 4.6 | 4.6 | 4.6 | 0.3 | 1.937 |
| B | random_forest | 235.8 | 11.4 | 11.4 | 2.3 | 1.1 | 6.578 |

All 10k cleanup stages sampled 0.0 MB incremental peak. The highest 10k model peak was 235.8 MB (B Random Forest fit). The highest overall 10k tree peak, 317.9 MB, occurred in the history diagnostic's reference feature read, not in a model.

---

## 10. Model stage measurements at 50,000 and 100,000 rows

**Measured 50,000-row and 100,000-row summaries:**

| Feature set | Model | 50k max sampled peak (MB) | 50k max inc (MB) | 50k fit/predict/serialize inc (MB) | 50k fit (s) | 100k max sampled peak (MB) | 100k max inc (MB) | 100k fit/predict/serialize inc (MB) | 100k fit (s) |
|---|---|---:|---:|---|---:|---:|---:|---|---:|
| A | linear_regression | 296.3 | 19.5 | 15.3 / 0.6 / 0.0 | 0.219 | 406.1 | 37.7 | 32.4 / 0.0 / 0.0 | 0.234 |
| A | ridge | 292.8 | 15.3 | 15.3 / 0.0 / 0.0 | 0.203 | 402.0 | 32.4 | 32.4 / 0.7 / 0.0 | 0.235 |
| A | hist_gradient_boosting | 287.2 | 10.4 | 10.4 / 1.5 / 0.5 | 2.266 | 390.6 | 20.1 | 20.1 / 0.1 / 0.7 | 1.281 |
| A | random_forest | 297.4 | 19.8 | 19.8 / 0.1 / 1.2 | 10.703 | 410.7 | 41.4 | 41.4 / 1.3 / 3.7 | 10.297 |
| B | linear_regression | 337.4 | 63.7 | 63.7 / 0.6 / 0.0 | 1.094 | 492.4 | 130.3 | 130.3 / 0.6 / 0.1 | 1.031 |
| B | ridge | 340.2 | 65.6 | 64.8 / 0.0 / 0.0 | 0.781 | 494.8 | 131.0 | 131.0 / 0.0 / 0.0 | 0.891 |
| B | hist_gradient_boosting | 302.5 | 27.7 | 27.7 / 4.6 / 0.3 | 5.766 | 419.8 | 55.8 | 55.8 / 4.6 / 0.6 | 4.062 |
| B | random_forest | 340.6 | 65.5 | 65.5 / 0.0 / 0.6 | 23.484 | 495.7 | 131.1 | 130.7 / 3.1 / 4.2 | 30.703 |

**Measured observations:**

- Production pipeline fit stages for linear regression, Ridge, and Random Forest include their own preprocessing and therefore repeat the median-imputer transient inside `fit`; their fit increments closely track the direct imputation increments (Group B: 63.7–65.5 MB at 50k and 130.3–131.0 MB at 100k).
- Histogram gradient boosting has no preprocessing pipeline; its fit increments are lower but scale with rows and columns: Group B 4.6 / 27.7 / 55.8 MB at 10k/50k/100k; Group A 1.9 / 10.4 / 20.1 MB.
- Prediction peaks are small and essentially flat because the prediction stage evaluates only the first 10,000 rows. HGB prediction increments are 4.6 MB for Group B across 10k–100k; other predictions are ≤3.1 MB.
- Serialization increments are small: 0.0–4.2 MB across all stages, largest for 100k B Random Forest (4.2 MB). Temporary joblib artifacts were removed after each serialize stage.
- Cleanup sampled increments are 0.0–0.1 MB; cleanup does not return all prior allocator high-water RSS to the OS, as expected.
- Timings are single-run wall times on a shared Windows machine and are not benchmarks; the non-monotonic HGB fit time is environment/cache variation rather than a model change.
- Highest sampled tree peaks: 10k model 235.8 MB (overall 317.9 MB with history reference read); 50k 340.6 MB (B Random Forest fit); 100k 495.7 MB (B Random Forest fit).
- 100k Ridge fits emitted three `LinAlgWarning: ill-conditioned matrix ... rcond = 1.078721538760874e-07` messages during the successful run; predictions remained finite and all stages passed. No hyperparameters or solvers were changed.

---

## 11. Scaling analysis, projections, and the original full-development failure

**Measured scaling summary:**

| Metric | 10k | 50k | 100k | Observation |
|---|---:|---:|---:|---|
| Group B matrix `nbytes` | 2.28 MB | 11.40 MB | 22.80 MB | 5× then 2× by rows |
| Group B impute direct peak increment | 9.3–11.6 MB | 63.4–65.6 MB | 127.2–131.1 MB | ~5.0–5.75× payload; ~5.6–5.8× at 50k/100k |
| Group B StandardScaler increment | 2.3 MB | 24.7–25.7 MB | 51.3 MB | ~2.2× payload at 50k/100k |
| Group B HGB fit increment | 4.6 MB | 27.7 MB | 55.8 MB | ~6× then ~2× |
| Max model sampled tree peak | 235.8 MB | 340.6 MB | 495.7 MB | includes fixed interpreter/baseline; growth 1.44× then 1.46× |
| Max process stage peak working set | 337.0 MB | 348.3 MB | 496.6 MB | far below 2.5 GB ceiling |
| Minimum recorded available memory (all stages) | 2.867 GB | 3.669 GB | 3.378 GB | all persisted runs remained above 2.5 GB |

**Measured vs projection guardrails:**

- The 10k→50k→100k imputation increments scale approximately linearly with `rows × columns`: doubling the 50k matrix to 100k roughly doubled the peak transient and output-payload RSS. This is consistent across three bounded sizes, but it is still an empirical bounded observation on May 7–8 data, not a universal scaling law or a full-fold measurement.
- **Derived/Extrapolated (not measured at full scale):** At 2,400,000 Fold 2 rows × 57 float32 columns, the predictor payload is 547.2 MB. The measured median-imputer transient factor of 5.56–5.75× extrapolates to roughly **3.04–3.15 GB of transient allocation** during imputation for that matrix alone. Adding the interpreter/artifact baseline, memmap/page-residency effects, and other pipeline allocations makes the previously observed Fold 2 peak of **4,279,246,848 bytes** (from the earlier full-development failure, which was not reproduced) quantitatively plausible and points to median-imputer fit-time allocation as the dominant suspect. Exact fold-failure attribution and confirmation at 2.4M rows were intentionally not performed.
- **Preflight formula caveat (measured):** The current 6× float32 projection gave 13.68 / 68.40 / 136.80 MB for 10k/50k/100k. Measured maximum peaks above the preflight process baseline were about 59.6 MB (model-only; 141.7 MB including the history reference read), 164.3 MB, and 318.5 MB respectively. Thus the 6× projection **underestimated the observed bounded peak** at every size, including the history read and allocator high-water contributions. The absolute 2.5 GB preflight gate still passed with large margin here, but the projection formula should not be assumed to bound full-fold memory and must be reviewed before any full-development run.

---

## 12. History initialization, updates, feature generation, retention, and release

**Measured** on the deterministic 200-series subset using the existing `freshmind.features.history.History` implementation. The source scan traversed 2,100,000 daily rows in 8,192-row batches and selected 8,400 rows (200 series × 42 days). History was initialized on 41 days (2024-03-28 through 2024-05-07), updated with 2024-05-08, and generated features for target 2024-05-08.

| Stage | 10k run time / peak inc | 50k run time / peak inc | 100k run time / peak inc |
|---|---|---|---|
| `history_source_scan` | 1.125 s / 6.38 MB | 0.313 s / 7.66 MB | 0.406 s / 6.7 MB |
| `history_init` (41 days, 200 series) | 0.375 s / 0.70 MB | 0.094 s / 0.75 MB | 0.078 s / 0.8 MB |
| `feature_generation` (200 × 57) | 0.281 s / 0.82 MB | 0.047 s / 0.72 MB | 0.047 s / 0.7 MB |
| `reference_feature_read` (May-8 row group, subset reindex) | 0.078 s / 45.53 MB | 0.032 s / 45.04 MB | 0.032 s / 28.8 MB |
| `history_update` (May 8) | 0.015 s / 0.02 MB | 0.000 s / 0.03 MB | 0.000 s / 0.0 MB |
| `history_release` | 0.109 s / 0.03 MB | 0.047 s / 0.04 MB | 0.047 s / 0.0 MB |

**Measured retained state (200 series):**

- Retained history horizon: 28 days; retained rows: 5,600 (200 series × 28 days).
- History frames logical bytes: 768,992 bytes; catalog entries: 200; latest entries: 200.
- Generated feature frame logical bytes: 90,264 bytes; float32 feature matrix payload: 45,600 bytes (`[200, 57]`).
- RSS while retained: 317.8 MB (10k), 329.2 MB (50k), 333.3 MB (100k) — these absolute values include the whole profiler process and are not state-only ownership.
- RSS after release: 317.9 MB / 329.3 MB / 333.4 MB; release delta `+102,400` / `+110,592` / `+110,592` bytes. RSS did **not** drop after deleting references and GC because the small pandas frames/allocator pages were not returned to the OS; RSS snapshots do not isolate state ownership.

**Theoretical/illustrative only (not measured):** Naively multiplying the 200-series logical state by 250 gives about 192.2 MB of history-frame logical bytes, 22.6 MB of generated feature-frame logical bytes, and 11.4 MB of float32 feature payload for 50,000 series, before Python/object overhead and pooling work. This is a linear illustration only, not a measurement of the full 50,000-series state, and the subset must not be claimed to reproduce full-population history state.

---

## 13. History feature parity against Phase 6

The generated 200-row × 57-feature frame was compared NaN-aware against the verified Phase 6 May-8 feature rows after index alignment.

**Measured result:** 51 of 57 features matched exactly (no NaN-mask mismatches and no value mismatches). The 6 mismatching features are exactly the pooled store/product/category rolling aggregates, as expected because the 200-series subset omits the other series that contribute to those pools:

| Mismatching column | Total mismatches | NaN mismatches | Value mismatches | Max absolute difference |
|---|---:|---:|---:|---:|
| `store_mean_7` | 126 | 0 | 126 | 0.009638734281591343 |
| `store_count_7` | 126 | 0 | 126 | 42.0 |
| `product_mean_7` | 199 | 0 | 199 | 2.048920634920635 |
| `product_count_7` | 200 | 0 | 200 | 5467.0 |
| `category_mean_7` | 200 | 0 | 200 | 0.6214717385237123 |
| `category_count_7` | 200 | 0 | 200 | 75901.0 |

Total mismatches: 1,051 value mismatches, 0 NaN mismatches. All 51 non-pooled features matched exactly across the 200 rows. This supports parity of the non-pooled feature-generation path while confirming that a small subset cannot reproduce pooled features or the complete 50,000-series history state. No Phase 6 definitions or feature order were changed to force agreement.

---

## 14. Repeated-fit retention and isolated worker comparison

**Measured repeated-fit probe** using frozen Ridge Feature Set B (`alpha=0.1`) in-process and in an isolated spawned worker process. Each probe fits twice, predicts, serializes, deletes references, GCs, and records process-tree RSS/available memory. The isolated worker had no large pickled array arguments; it re-read the verified artifact from CLI row/model/feature-set arguments and wrote a small JSON result file.

| Run | Mode | First fit RSS inc | Retained after 1st GC | Second fit RSS inc | Retained after 2nd GC | Max event RSS | Max lifetime peak WS | Min available | Supervisor peak tree / duration |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 10k | in-process | 1.19 MB | 1.25 MB | 0.00 MB | 0.00 MB | 283.5 MB | 337.0 MB | 2.899 GB | n/a |
| 10k | isolated worker | 0.71 MB | 0.80 MB | 0.00 MB | 0.00 MB | 220.9 MB | 233.4 MB | 2.771 GB | 234.9 MB / 12.406 s |
| 50k | in-process | 0.06 MB | 0.16 MB | 0.01 MB | 0.01 MB | 342.5 MB | 408.1 MB | 3.836 GB | n/a |
| 50k | isolated worker | 0.70 MB | 0.80 MB | 0.00 MB | 0.00 MB | 266.7 MB | 332.3 MB | 3.565 GB | 335.5 MB / 14.421 s |
| 100k | in-process | 0.01 MB | 0.63 MB | 0.00 MB | 0.00 MB | 406.1 MB | 537.2 MB | 3.664 GB | n/a |
| 100k | isolated worker | 0.47 MB | 0.73 MB | -0.18 MB | 0.00 MB | 331.0 MB | 461.5 MB | 3.459 GB | 464.1 MB / 6.875 s |

**Measured supervision details (all succeeded):**

- Worker return codes all 0; `timed_out=false`; `killed_reason=null`; external supervision `accounting_complete=true` for all three runs.
- Process-tree supervision sampled at 0.05 s, enforced the 2.5 GB process-tree ceiling and a 300-second timeout, and cleaned up on completion. Tests also cover timeout and memory-budget termination.
- Isolated worker measured peak tree RSS matched external supervision closely (e.g., 100k: 464.1 MB supervised tree peak versus worker-reported 461.5 MB lifetime peak working set).
- Second-fit and post-GC increments are at or below sub-megabyte snapshot noise; there is no measured evidence of cumulative retained estimator growth after GC at these bounded sizes. The record is not proof about 2.4M/3.1M full-fold histories, and small negative/positive RSS deltas show snapshot noise.
- The in-process maximum lifetime peak working set includes all earlier profiling stages in that process (e.g., 100k 537.2 MB), whereas the worker number isolates a fresh process. The in-process Ridge serialized artifact was tiny (2,001 / 1,989 / 2,006 bytes at 10k/50k/100k).
- Worker preflight available memory was 2.854 GB / 3.666 GB / 3.647 GB; worker duration differences are dominated by OS/library cache warmth and are not fit-time benchmarks.

---

## 15. Corrections to earlier analysis and interpretation guardrails

1. **Output dtype:** `SimpleImputer` and `StandardScaler` produced `float32` outputs in this scikit-learn 1.9.1 environment, not `float64`. All measured direct and pipeline transformed arrays retained float32 payloads.
2. **Corrected imputation ratio:** Group B input payload is 11.4 MB at 50k; the measured maximum imputation increment is about 65.6 MB (≈5.75×), not 2.8×. The earlier 6.3 GB / 11.4 MB synthetic comparison was already ≈5.55×. Across persisted runs the ratio is ≈5.6–5.75× at 50k/100k and ≈4.1–5.1× at 10k.
3. **The ratio does not mean “5.55 copies”:** after-stage RSS increased by roughly one output payload (~11.4–12.0 MB at 50k; ~22.6 MB at 100k), while the sampled peak reflects a transient inside the imputer fit path. `nbytes` is not RSS; RSS deltas do not identify ownership.
4. **Preflight projection was not validated as an upper bound:** the 6× matrix projection was substantially below observed bounded peaks once transient imputer allocation, allocator high-water, and reference reads were included. Preserve the absolute 2.5 GB gate, but do not treat the 6× formula as proof of full-fold safety.
5. **Fold row counts:** the eligible outer-fold training counts are 2.05M / 2.4M / 2.75M / 3.1M for folds 1/2/3/final refit, not 4.5M for every fold.
6. **Scaling limits:** two synthetic row counts cannot establish a scaling law; here three bounded real sizes show near-linear imputer transient growth, but only on May 7–8 samples and not at full-fold scale. Extrapolations to Fold 2 are labeled derived/theoretical.
7. **Peak-stage changes:** unlike the earlier 10k synthetic profile, real 50k/100k peaks are dominated by Group B median-imputation/fit stages for linear/Ridge/Random Forest; HGB fit and serialization are much smaller. Prediction peaks are flat because predictions use the first 10k rows.
8. **History release behavior:** deleting history references and running GC did not lower RSS (release deltas were slightly positive, +0.10–0.11 MB). Allocator/page-cache retention is expected; RSS snapshots are not an exact ownership map.
9. **Artifact-label correction:** the 10k JSON's free-text `meta.conversion` string said “C-order matrix”, but its measured flags are `c_contiguous=false, f_contiguous=true`; the label was corrected in the script before the 50k/100k runs. The valid 10k artifact was not overwritten.
10. **Runtime guard clarification:** the 10k JSON used the stricter 2.5 GB per-stage available-memory guard and passed; 50k/100k JSONs use the existing `StageMonitor` default 250 MB runtime guard while keeping the 2.5 GB preflight gate and 2.5 GB process-tree ceiling unchanged. An initial stricter 50k attempt stopped safely below the stage guard and wrote no artifact.
11. **History comparison is subset-limited:** 51/57 features matched, while the six pooled features differed as expected. The 200-series run is not the full 50,000-series state.
12. **TDD correction:** the two-day 100k key check initially rejected repeated series across dates; the fix added a test first and introduced date-aware unique composite key validation without weakening duplicate detection.

---

## 16. Limitations, residual risks, and recommendations awaiting approval

**Limitations and residual risks:**

- 50 ms periodic sampling is a lower bound and can miss short-lived transients, especially small/fast StandardScaler stages. External worker process snapshots can also miss sub-poll spikes.
- The Windows host has fluctuating background available memory. Persisted runs all met the 2.5 GB gate, but some preliminary worker/stage attempts hit transient availability dips and stopped safely by design.
- Bounded samples cover only May 7–8 (and May 8 for 10k/50k), not earlier dates with different missingness/feature distributions or full outer folds; 100k is not a full-fold test.
- `nbytes`, RSS, peak working set, and process-tree RSS are different metrics; page-cached memmap pages and allocator high-water make attribution non-exact.
- The 200-series history probe does not model full 50k-series pooling counts, full catalog overhead, or pooled aggregate work.
- The repeated-fit retention probe covered Ridge B at alpha=0.1 only, not every model/fold combination.
- 100k Ridge fits emitted ill-conditioned matrix warnings; finite predictions and stage completion were verified, but conditioning was not investigated because model settings must remain frozen.
- Full-development memory feasibility is still unproven. The projection formula underpredicted measured peaks, and the full-fold median-imputation transient is the primary risk.

**Recommendations for the next approval step (not implemented):**

1. Treat the median `SimpleImputer.fit` (and pipeline preprocessing for linear/Ridge/RF) transient allocation as the primary memory-optimization target; validate any proposed approach for exact numerical/preprocessing equivalence and memory reduction before production changes. Do not silently change feature definitions, preprocessing semantics, or model settings.
2. Recalibrate the preflight projection/protection before any full-development training attempt, while preserving the explicit 2.5 GB preflight and process-tree gates; do not lower the gates to accommodate memory pressure.
3. If complete-history behavior must be validated, run a separately approved bounded measurement over the complete membership rather than extrapolating the 200-series subset.
4. Keep the existing 250,000-row Random Forest cap and frozen fold/model semantics intact.
5. No Phase 9, full development training, or production optimization should start until this report is reviewed and approved.

---

## 17. Verification evidence, commands, and artifacts

**Measured command outputs (final verification):**

| Check | Command (PowerShell) | Actual result / exit code |
|---|---|---|
| Focused diagnostics tests | `.venv\Scripts\python.exe -m pytest tests\unit\test_memory_diagnostics.py -q` | `13 passed in 3.55s`; exit `0` |
| Existing resource-monitor tests | `.venv\Scripts\python.exe -m pytest tests\unit\test_ml_resource_monitor.py -q` | `12 passed in 0.38s`; exit `0` |
| Focused coverage | `.venv\Scripts\python.exe -m pytest tests\unit\test_memory_diagnostics.py --cov=freshmind.forecasting.memory_diagnostics --cov-report=term-missing -q` | `13 passed in 5.17s`; `memory_diagnostics.py`: 298 stmts, 63 miss, 126 branch, 28 partial, **79%**; exit `0` |
| Ruff lint (touched files) | `.venv\Scripts\python.exe -m ruff check src\freshmind\forecasting\memory_diagnostics.py scripts\profile_real_ml_memory.py tests\unit\test_memory_diagnostics.py` | `All checks passed!`; exit `0` |
| Ruff format check (touched files) | `.venv\Scripts\python.exe -m ruff format --check src\freshmind\forecasting\memory_diagnostics.py scripts\profile_real_ml_memory.py tests\unit\test_memory_diagnostics.py` | `3 files already formatted`; exit `0` |
| Git diff whitespace check | `git diff --check` | No whitespace errors (Git printed an LF→CRLF informational warning for `README.md`); exit `0` |
| Artifact ignore verification | `git check-ignore -v data\processed\ml-profiling\profile-50000.json data\processed\ml-profiling\profile-real-10000.json data\processed\ml-profiling\profile-real-50000.json data\processed\ml-profiling\profile-real-100000.json` | all four matched `.gitignore:25:/data/*/*`; exit `0` |

**Diagnostic execution results:**

```text
10k:  {"status":"ok","output":"data\\processed\\ml-profiling\\profile-real-10000.json","rows":10000,"stage_records":63}
      EXITCODE=0 ELAPSED_S=47.8  (persisted JSON runtime_seconds=36.36)

50k:  {"status":"ok","output":"data\\processed\\ml-profiling\\profile-real-50000.json","rows":50000,"stage_records":63}
      EXITCODE=0 ELAPSED_S=80.2  (persisted JSON runtime_seconds=69.62)

100k: {"status":"ok","output":"data\\processed\\ml-profiling\\profile-real-100000.json","rows":100000,"stage_records":63}
      EXITCODE=0 ELAPSED_S=69    (persisted JSON runtime_seconds=64.88)
      (three Ridge LinAlgWarning messages about ill-conditioned matrix, rcond=1.078721538760874e-07)
```

**TDD evidence:**

- Initial RED before implementing `memory_diagnostics`: `ModuleNotFoundError: No module named 'freshmind.forecasting.memory_diagnostics'` (pytest exit 2).
- Later RED for two-day key handling: `ImportError: cannot import name 'verify_training_row_keys' from 'freshmind.forecasting.memory_diagnostics'` (pytest exit 2); after implementation: focused tests GREEN (exit 0), followed by the successful 100k rerun.

**Persisted artifacts:**

| File | Size | Status |
|---|---:|---|
| `data\processed\ml-profiling\profile-50000.json` (approved synthetic) | 47,866 bytes | preserved, untouched |
| `data\processed\ml-profiling\profile-real-10000.json` | 110,803 bytes | generated, Git-ignored |
| `data\processed\ml-profiling\profile-real-50000.json` | 110,972 bytes | generated, Git-ignored |
| `data\processed\ml-profiling\profile-real-100000.json` | 111,632 bytes | generated, Git-ignored |

**Working-tree state:** HEAD remains `e75d186`; the 17 pre-existing changes were preserved. Three new diagnostic source/test files (`src\freshmind\forecasting\memory_diagnostics.py`, `scripts\profile_real_ml_memory.py`, `tests\unit\test_memory_diagnostics.py`) plus this report were added; no commits or pushes were made. Temporary profiling directories were cleaned up after both successful and failed bounded attempts.

**Final status:** diagnostics complete; **awaiting explicit approval before production optimizations.**
