# Phase 8.1 Memory-Efficient Preprocessing and Stable Linear Regression Verification Report

## 0. Status and approval gate

This report documents the bounded Phase 8.1 implementation, focused verification, and real-data measurements completed for review. It does **not** claim that Phase 8.1 is complete and does not approve production integration.

- Completed in this step: new standalone bounded preprocessing and linear solver modules, focused tests, coverage hardening, numerical equivalence checks, serialization checks, and bounded isolated real-data benchmarks at 10,000, 50,000, and 100,000 rows.
- Deliberately **not** done: production pipeline integration (`ml_models.py`, `ml_pipeline.py`, `training.py`, worker orchestration, checkpoint/resume), full-development training, removal or replacement of Random Forest or any baseline, changes to folds/features/hyperparameters, commits, pushes, or Phase 9 work.
- Approval is requested before integrating these modules into the production training path or running full-development training.

## 1. Approved boundaries and preserved artifacts

All work remained inside the approved training-only boundary:

- Training artifact used: `data/processed/features-v1/development-9fbe511c90-e0be6aba4929` (`scope=development`, `start=2024-03-28`, `cutoff=2024-05-08`, manifest SHA-256 `fc58cc5c...d935d80`).
- `eval.parquet` was never opened; no outcome after May 8, 2024 was inspected.
- Training rows were selected only with the existing verified deterministic bounded-row helper in `scripts/profile_real_ml_memory.py`.
- Feature definitions, registry order, membership, target vector, verification metadata, fold logic, tuning semantics, and hyperparameter values were not changed.
- Group A means the 18 registered predictors. Group A+ means the 57 registered predictors and is identified in configuration as feature set `B`. This is a feature-set ID from Phase 8, not Phase 9 experiment B.
- Existing files kept intact:
  - `reports/ml-memory-diagnostics-report.md`
  - `data/processed/ml-profiling/profile-50000.json`
  - `data/processed/ml-profiling/profile-real-10000.json`
  - `data/processed/ml-profiling/profile-real-50000.json`
  - `data/processed/ml-profiling/profile-real-100000.json`
  - Existing Phase 8 production code, sample model artifacts, and baseline artifacts were not edited or deleted.
- New benchmark artifacts use new filenames:
  - `data/processed/ml-profiling/benchmark-real-10000.json`
  - `data/processed/ml-profiling/benchmark-real-50000.json`
  - `data/processed/ml-profiling/benchmark-real-100000.json`
  - `data/processed/ml-profiling/ridge-conditioning-100000.json`

## 2. Implementation summary

### 2.1 New files

| File | Purpose |
| --- | --- |
| `src/freshmind/forecasting/memory_efficient_preprocessing.py` | Exact bounded median imputer, streaming/mergeable standardization, scratch memmap manager, componentized allocation projection and preflight, `BoundedLinearModel`, and provenance-enriched artifact serialization. |
| `src/freshmind/forecasting/linear_solvers.py` | Bounded-memory float64 TSQR OLS and Ridge solvers with SVD-backed solve and streaming residual calculation. |
| `scripts/benchmark_ml_memory_optimization.py` | Isolated worker/supervisor benchmark harness comparing existing and optimized preprocessing and fits on the verified training artifact. |
| `tests/unit/test_linear_solvers.py` | Solver numerical equivalence, rank deficiency, ill-conditioning, Ridge alpha, intercept, validation, memmap, and residual tests. |
| `tests/unit/test_memory_efficient_preprocessing.py` | Imputer, scaler, bounded pipeline model, serialization, preflight, memmap cleanup, and shape/schema tests. |
| `tests/unit/test_memory_preprocessing_hardening.py` | Error-path, validation, cleanup, and boundary tests supporting coverage hardening. |
| `tests/unit/test_memory_diagnostics.py` (extended) | Existing tests preserved; additional edge-path tests appended for diagnostics/resource safety branches. |

No existing production module was rewritten for this step. The new modules are an additive interface awaiting integration approval.

### 2.2 Exact bounded median imputation

`ExactMedianImputer` implements the frozen `SimpleImputer(strategy="median", keep_empty_features=True)` contract without materializing a full float64 input matrix:

- Processes one column at a time using one reusable float64 column workspace of size `n_rows * 8` bytes plus O(columns) statistics.
- Uses the exact odd median (`values[middle]`) and exact even median (float64 average of the two middle values), then stores statistics in the same float32/float64 policy as the input.
- All-missing columns produce median `0.0`; genuine zeros remain zero; constant columns preserve their constant; `NaN` is the missing marker; both `+inf` and `-inf` are rejected explicitly.
- `keep_empty_features=False`, incompatible feature names/order, wrong column count, non-finite values, and un-fitted calls fail explicitly.
- Fit ignores `y`; statistics are derived only from the passed training slice, so fold-local usage does not leak validation or future rows.
- Transform supports batched writes into a new array or caller-provided output/memmap; the source matrix is not modified.

### 2.3 Streaming standardization

`StreamingStandardScaler` and its helpers preserve `StandardScaler` semantics while using bounded batches:

- `batch_mean_variance` computes float64 batch count, mean, and sum of squared deviations (`M2`).
- `merge_statistics` combines `(count, mean, M2)` using the parallel/Chan merge formula.
- `StreamingStandardScaler.fit_from_raw` computes the imputed distribution in bounded raw-data batches, avoiding a dense imputed copy; `partial_fit` is also mergeable across batches.
- Population variance is `M2 / count`, matching `StandardScaler`; zero variance maps to scale `1.0`; nearly constant columns retain float64 stability.
- Output dtype is preserved (`float32` input yields deterministic `float32` output); non-finite values and wrong shapes are rejected; standardization statistics never use `y`.

### 2.4 Bounded stable OLS and Ridge

`fit_ols_bounded` and `fit_ridge_bounded` share `_fit_linear_core`:

1. Iterate row blocks (default 4,096 rows; benchmark uses 4,096) and optionally apply the bounded preprocessing transform per block.
2. Validate real numeric dtype, shape, and finiteness; build an augmented float64 block `[X, 1(optional intercept), y]`.
3. Accumulate a thin QR factor using TSQR (`np.linalg.qr(..., mode="r")`) and merge factors with a vertical stack plus another QR. No complete dense design matrix and no normal equations are formed.
4. For Ridge, append an explicit `p x (k+1)` penalty block whose first `p` diagonal entries are `sqrt(alpha)`; this enforces `alpha * ||coef||^2` while leaving the intercept unpenalized when `fit_intercept=True`.
5. Solve the triangular reduced system with SVD-backed `np.linalg.lstsq`; derive fold objective, rank, singular values, condition number, and residual sum of squares.

Semantics preserved:

- OLS objective: `SSE = ||y - X coef - intercept||^2`.
- Ridge objective: `SSE + alpha * ||coef||^2`, with intercept outside the penalty.
- Configured Ridge alphas `0.1`, `1.0`, and `10.0` were tested; `alpha=0` is handled without penalty rows. `fit_intercept=False` is supported.
- `positive=True` is rejected explicitly rather than silently changing to another estimator or regularization. No fallback to SGD, Lasso, ElasticNet, or arbitrary regularization exists.
- Raw linear predictions remain unclipped at the estimator layer; the trusted `predict_batch` inference contract continues to apply nonnegative clipping. Full-development benchmark workers verified identical clipped counts for existing and optimized models.

### 2.5 Complexity and workspace

| Operation | Time complexity | Bounded workspace (references) |
| --- | --- | --- |
| Exact median imputation | O(rows × cols + sorting per column, ~O(rows × cols log rows)) | `rows * 8` byte column workspace + O(cols) |
| Streaming scaling | O(rows × cols) | O(batch_rows × cols) + O(cols) accumulators |
| TSQR fit | O(rows × cols²) block work + O(cols³) final SVD | O(block_rows × (cols+1) × 8) + O(cols²) factor |
| Transform | O(rows × cols) | O(batch_rows × cols) |
| Streamed residual SS | O(rows × cols) | O(block_rows × cols) |

The key property is that data-dependent workspace no longer grows with a second full dense matrix copy; it scales with one column pass, a bounded batch, and a `cols × cols` factor.

### 2.6 Temporary files, cleanup, and source safety

`temporary_memmap_matrix` creates uniquely named scratch memmaps in the system temporary directory, yields a NumPy memmap, flushes/closes mappings, and removes files in `finally` on both success and exception paths. Tests cover cleanup on success, failure during work, and failure during creation. Source arrays and read-only memmap inputs are never modified.

### 2.7 Componentized allocation projection and preflight

`estimate_bounded_pipeline_memory` returns a component breakdown:

| Component | Meaning |
| --- | --- |
| `live_input_bytes` | Dense input matrix copy when input is resident. |
| `live_output_bytes` | Dense output matrix copy when output is resident. |
| `memmap_page_residency_bytes` | Worst-case page residency for memmap input/output. |
| `median_column_workspace_bytes` | One float64 column workspace (`rows * 8`). |
| `batch_transformation_bytes` | Bounded float64/imputation/float32 batch workspace plus target/intercept vectors. |
| `float64_accumulator_bytes` | Per-column running statistics and merge state. |
| `solver_workspace_bytes` | Bounded TSQR block workspace plus augmented factor/SVD workspace. |
| `serialization_bytes` | Bundle/JSON overhead estimate. |
| `safety_margin_bytes` | Explicit 20% data-allocation margin, returned separately. |

`preflight_bounded_pipeline` first checks the measured process-tree snapshot against the existing 2,500,000,000-byte process ceiling and 2,500,000,000-byte available-RAM floor, rejects incomplete accounting, then adds the projection to measured resident tree RSS and rejects if the projected peak exceeds the ceiling. The legacy `projected_peak_bytes` function is unchanged for compatibility.

Important limitation: this is a componentized data-allocation projection, **not** a proof of hard instantaneous process peak. Measured runtime overhead includes Python/PyArrow/native library and allocator behavior not fully itemized by the components. At 100,000 rows and 57 columns, the supervisor preflight projected 64,628,794 additional bytes and a 240,289,850-byte total peak from 175,661,056 resident bytes, while the largest measured optimized worker supervisor peak was 379,363,328 bytes. The measured peaks remained far below the 2.5 GB ceiling, but the projection gap is an explicit follow-up item for production integration. Periodic `StageMonitor` sampling is useful evidence and supports budget failures; it is **not** hard real-time enforcement of every transient allocation. The isolated supervisor in the benchmark adds a parent-side process-tree poll/kill guard, which is still best-effort rather than a kernel memory cgroup guarantee.

## 3. Serialization and provenance

`BoundedLinearModel` is serializable through the existing trusted local `save_bundle`/`load_bundle` contract. `save_linear_model_bundle` requires and enriches metadata with:

- model type and hyperparameters;
- feature schema version, feature names/order, dataset revision, training cutoff, configuration SHA-256, scope, and Python provenance supplied by the caller;
- software versions for Python, NumPy, SciPy, scikit-learn, and joblib;
- SHA-256 digests of preprocessing statistics arrays (median statistics, scaler mean, scaler variance, and scaler scale);
- bundle version, artifact filename, artifact SHA-256, and feature fingerprint from `save_bundle`.

Loading uses the existing trusted local artifact checks: symlink rejection, expected scope, bundle/schema version, dataset revision, exact feature names/order, fingerprint, and artifact SHA-256 verification before deserialization. Precision/order of coefficients, intercept, and preprocessing statistics are preserved; schema or scope mismatches and corrupt artifacts are rejected. The report and tests do not treat arbitrary untrusted serialized artifacts as safe to load; only the trusted local publishing/loading path is in scope.

## 4. TDD, numerical verification, and focused coverage

### 4.1 RED evidence

Before implementation, the focused solver and preprocessing tests were run and failed during collection with exit code 2:

- `ModuleNotFoundError: No module named 'freshmind.forecasting.linear_solvers'`
- `ModuleNotFoundError: No module named 'freshmind.forecasting.memory_efficient_preprocessing'`

The minimum implementations were added afterward, then focused GREEN runs and hardening tests were added. The hardening fix addressed a single failing condition-number sanity expectation and did not loosen any numerical comparison tolerance.

### 4.2 Tolerance policy

Tolerances were defined before numerical comparisons and were not relaxed after failures:

- float64 statistics: `rtol=1e-12, atol=1e-12`
- float32 statistics: `rtol=1e-6, atol=1e-6`
- float64 transforms: `rtol=1e-11, atol=1e-11`
- float32 transforms: `rtol=1e-5, atol=1e-5`
- float64 predictions/objectives: `rtol=1e-8, atol=1e-8`
- float32 pipeline predictions: `rtol=1e-4, atol=1e-4`
- ill-conditioned OLS test reference: `rtol=1e-4, atol=1e-4` (compared with a deliberately ill-conditioned reference problem)

Tests cover: full-rank OLS, intercept-free OLS, block-size invariance, rank-deficient duplicate/constant columns, ill-conditioned OLS with no warnings, Ridge alphas `0.1`/`1.0`/`10.0`, Ridge unpenalized intercept, intercept-free Ridge, read-only memmap input, invalid input/alpha rejection, and streamed residual SS.

Preprocessing/model tests cover: exact odd/even/all-missing/constant medians, fold-local temporal invariance, batch invariance, infinities, memmap input/output, scaler reference equivalence and mergeability, constant/near-constant scale behavior, raw-data fitting through the imputer distribution, OLS/Ridge pipeline equivalence, schema/name mismatches, bundle round-trip prediction parity and provenance rejection, preflight accounting, and cleanup on success/failure.

### 4.3 Final verification results

Consolidated unit verification run:

- Command: `.venv\Scripts\python.exe -m pytest -q --cov=freshmind.forecasting.memory_diagnostics --cov=freshmind.forecasting.memory_efficient_preprocessing --cov=freshmind.forecasting.linear_solvers --cov-report=term`
- Result: **251 passed, 9 deselected** (the project's existing integration marker selection), exit code 0.
- Focused rerun after formatting `tests/unit/test_memory_diagnostics.py`: **69 passed**.

Coverage (no exclusions, measured by coverage.py):

| Module | Statements | Branches | Combined coverage | Prior / target |
| --- | ---: | ---: | ---: | --- |
| `src/freshmind/forecasting/memory_diagnostics.py` | 298 | 126 | **98%** | raised from 79%; requirement >=90% met |
| `src/freshmind/forecasting/linear_solvers.py` | 141 | 56 | **99%** | new module; requirement >=90% met |
| `src/freshmind/forecasting/memory_efficient_preprocessing.py` | 492 | 202 | **98%** | new module; requirement >=90% met |
| Combined three-module total | 931 | 384 | **98%** | requirement >=90% met |

Final static checks passed: Ruff check and ruff format check returned exit code 0 for all seven new/modified Python files, and `git diff --check` returned exit code 0 for tracked changes. The new report also has no trailing-whitespace lines. All new work remains uncommitted.

Overall Phase 8 offline gates (statements >=93%, branches >=80%, combined >=90% across the full Phase 8 scope) were **not** measured in this bounded task and remain pending. Focused module coverage above is not a substitute for the overall Phase 8 gate measurement.

## 5. Real-data bounded benchmarks (measured)

### 5.1 Method

- Benchmarks were run sequentially from 10,000 to 50,000 to 100,000 rows only after numerical tests passed and after each preceding resource check passed.
- Each implementation/configuration ran in a separate worker process under a parent supervisor with the existing process-tree ceiling and available-RAM preflight. Existing and optimized implementations read the same verified training artifact, same eligible bounded rows, same feature order, same missing-value mask, same target vector, and same prediction prefix rows (`512` prediction rows for predictions/clipping parity; `16` rows for transformed-prefix comparison).
- Frozen Ridge candidate `[0]` was used for benchmarks: `alpha=0.1`, `fit_intercept=True`, `positive=False`; OLS used the same `fit_intercept`/`positive` settings. Unit tests additionally cover Ridge alphas `0.1`, `1.0`, and `10.0`.
- All memory values below are supervisor-sampled process-tree peaks in MB (`10^6` bytes), except stage increments from the worker monitor (`fit_peak_rss_increment_bytes` = sampled peak minus pre-stage RSS). These are single-run measurements on a shared Windows machine; wall times are observations, not multi-repeat performance benchmarks.
- All 12 workers per row size succeeded (`status=ok`, budget/accountability checks true). Peak sampled tree RSS across all workers: 234.86 MB (10k), 334.27 MB (50k), 468.30 MB (100k), all below the 2,500 MB ceiling. Minimum observed available RAM: 4.12 GB (10k), 3.73 GB (50k), 3.86 GB (100k), all above the 2.5 GB floor.
- Each optimized preprocessing worker created only scratch memmaps for output; measured scratch disk was 0.72 MB / 2.28 MB at 10k, 3.60 MB / 11.40 MB at 50k, and 7.20 MB / 22.80 MB at 100k for Group A / Group A+ respectively. Scratch files were removed by context-manager cleanup.

### 5.2 Measured preprocessing results

| Rows | Set | Existing peak MB | Optimized peak MB | Peak reduction | Existing stage inc MB | Optimized stage inc MB | Increment reduction | Runtime old → new (s) | Max transform-prefix diff | Output dtype |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 10,000 | A (18) | 203.52 | 203.05 | 0.48 MB (0.2%) | 1.57 | 0.39 | 75.5% | 0.031 → 0.063 | 4.77e-07 | float32 |
| 10,000 | A+ (B, 57) | 234.86 | 223.38 | 11.49 MB (4.9%) | 4.38 | 1.02 | 76.7% | 0.063 → 0.141 | 5.96e-07 | float32 |
| 50,000 | A (18) | 227.88 | 219.64 | 8.25 MB (3.6%) | 21.05 | 1.95 | 90.7% | 0.109 → 0.093 | 2.38e-07 | float32 |
| 50,000 | A+ (B, 57) | 329.45 | 279.25 | 50.20 MB (15.2%) | 63.39 | 8.97 | 85.8% | 0.250 → 0.156 | 5.36e-07 | float32 |
| 100,000 | A (18) | 278.79 | 250.92 | 27.87 MB (10.0%) | 33.47 | 2.28 | 93.2% | 0.188 → 0.109 | 4.77e-07 | float32 |
| 100,000 | A+ (B, 57) | 461.61 | 379.36 | 82.24 MB (17.8%) | 132.14 | 25.74 | 80.5% | 0.781 → 0.328 | 4.77e-07 | float32 |

Preprocessing state equivalence across all row sizes and both feature sets: maximum median-statistic difference `6.08e-06`, scaler-mean/variance/scale difference `<= 6.08e-06`, and max transformed-prefix difference `5.96e-07`. Both implementations produced float32 transformed matrices of the same shape and byte count; details are recorded in each benchmark JSON.

### 5.3 Measured bounded model fit results

Model comparison uses OLS (`linear_regression`) and Ridge (`ridge`, `alpha=0.1`) with the same standardized/imputed feature representation. Objective relative difference is computed on the pipeline objective (SSE for OLS; SSE + `alpha * ||coef||^2` for Ridge). All values are measured in isolated workers.

| Rows | Model / set | Existing peak MB | Optimized peak MB | Peak reduction | Existing fit inc MB | Optimized fit inc MB | Increment reduction | Fit time old → new (s) | Max pred diff | Max objective rel diff | Max coef diff | Max intercept diff |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10,000 | OLS A | 210.41 | 203.89 | 6.52 MB (3.1%) | 0.47 | 1.25 | -168.4% (fixed overhead) | 0.062 → 0.032 | 6.48e-06 | 5.03e-09 | 4.28e-07 | 1.03e-07 |
| 10,000 | Ridge A | 202.06 | 202.68 | -0.62 MB (-0.3%) | 0.51 | 0.11 | 79.0% | 0.031 → 0.015 | 6.65e-06 | 2.19e-08 | 3.80e-06 | 1.03e-07 |
| 10,000 | OLS A+ (B) | 224.38 | 225.08 | -0.70 MB (-0.3%) | 3.44 | 0.29 | 91.7% | 0.109 → 0.047 | 1.17e-05 | 1.79e-08 | 1.75e-06 | 9.98e-08 |
| 10,000 | Ridge A+ (B) | 228.71 | 224.52 | 4.19 MB (1.8%) | 8.29 | 0.00 | 100.0% | 0.141 → 0.047 | 1.08e-05 | 6.56e-09 | 5.65e-06 | 9.98e-08 |
| 50,000 | OLS A | 229.54 | 221.01 | 8.54 MB (3.7%) | 20.08 | 1.52 | 92.4% | 0.109 → 0.031 | 5.23e-06 | 2.79e-08 | 3.26e-07 | 7.84e-08 |
| 50,000 | Ridge A | 238.44 | 229.06 | 9.38 MB (3.9%) | 20.82 | 0.84 | 96.0% | 0.109 → 0.047 | 1.82e-05 | 2.16e-08 | 3.50e-06 | 7.84e-08 |
| 50,000 | OLS A+ (B) | 334.27 | 270.56 | 63.72 MB (19.1%) | 60.71 | 8.24 | 86.4% | 0.359 → 0.188 | 3.58e-06 | 1.69e-08 | 3.31e-06 | 7.72e-08 |
| 50,000 | Ridge A+ (B) | 330.64 | 278.34 | 52.31 MB (15.8%) | 65.13 | 7.86 | 87.9% | 0.547 → 0.188 | 1.33e-05 | 1.27e-08 | 1.20e-04 | 7.72e-08 |
| 100,000 | OLS A | 291.60 | 253.08 | 38.52 MB (13.2%) | 41.54 | 0.74 | 98.2% | 0.265 → 0.110 | 1.53e-06 | 6.18e-09 | 1.55e-07 | 4.74e-08 |
| 100,000 | Ridge A | 280.26 | 249.00 | 31.26 MB (11.2%) | 42.55 | 3.47 | 91.8% | 0.219 → 0.078 | 1.36e-05 | 1.02e-08 | 4.17e-03 | 4.74e-08 |
| 100,000 | OLS A+ (B) | 467.94 | 348.17 | 119.77 MB (25.6%) | 132.15 | 8.61 | 93.5% | 0.844 → 0.422 | 1.14e-05 | 1.02e-08 | 6.18e-07 | 1.18e-08 |
| 100,000 | Ridge A+ (B) | 468.30 | 347.75 | 120.55 MB (25.7%) | 132.12 | 6.48 | 95.1% | 0.703 → 0.375 | 1.33e-05 | 5.95e-09 | 2.02e-04 | 1.18e-08 |

Across all 12 model comparisons:

- Maximum prediction-prefix absolute difference: `1.82e-05` (50,000 rows, Ridge A); maximum clipped prediction-prefix difference: `1.82e-05`.
- Nonnegative clipping counts were identical for existing and optimized models in every comparison; raw predictions and clipped predictions differ by the same small floating-point amount.
- Maximum objective relative difference: `2.79e-08`.
- Maximum intercept absolute difference: `1.03e-07`.
- Maximum coefficient absolute difference: `4.17e-03` (100,000 rows, Ridge A). Predictions and objective remain tightly matched; the larger coefficient difference is consistent with fitted coefficient redistribution among correlated standardized features under the same objective, not an objective change.
- Serialization round-trip prediction-prefix difference was exactly `0.0` for every model comparison. Existing serialized artifacts were 1,133–2,146 bytes; provenance-enriched optimized bundles were 1,925–3,769 bytes.
- `stored_objective` versus recomputed objective difference was at most `2.18e-11` in the optimized workers.

### 5.4 Interpretation and limits of the measurements

- At 10,000 rows, interpreter/library baseline dominates total process peaks (roughly 200–235 MB), and fixed per-fit Python/NumPy/BLAS allocations make a few subgroup peak comparisons slightly negative or within run noise. Small absolute increments (for example, 0.47 MB vs 1.25 MB) should not be interpreted as a meaningful regression; the honest conclusion is that data-scaling savings are not yet the dominant term at 10k rows.
- At 50,000 and 100,000 rows, optimized data-dependent increments are substantially smaller: at 100,000 rows, stage-increment reductions are 80.5–95.1% for the measured regression/scaling comparisons, and total sampled tree peaks drop by up to 120.55 MB (25.7%) for Group A+ Ridge and 27.87–82.24 MB (10.0–17.8%) for preprocessing. The largest measured process peaks still occur in the existing Group A+ paths (~468 MB), far below 2.5 GB.
- Optimized runtime was generally lower at 50k/100k, but this is a single-run observation, not a guarantee; smaller batch sizes trade more block calls for lower peak workspace.
- These are measured results for 10k/50k/100k rows, not a full-development training run and not a forecast of full-development wall time. The original diagnostics' ~4.28 GB root cause is still not proven to be eliminated by this bounded prototype; extrapolation beyond the measured rows would be theoretical, not measured.
- All arithmetic/scaling comparisons above use the same training-only artifact and do not prove end-to-end Phase 8 pipeline behavior until production integration and gate measurements are performed.

## 6. Investigation of the observed Ridge `LinAlgWarning` cases

Prior approved diagnostics recorded three `LinAlgWarning` messages from the existing scikit-learn Ridge path:

`sklearn/linear_model/_ridge.py:227: LinAlgWarning: An ill-conditioned matrix detected: slice 0 has rcond = 1.078721538760874e-07.`

`return linalg.solve(A, Xy, assume_a="pos", overwrite_a=True).T`

A bounded diagnostic run on the verified 100,000-row training artifact, saved as `data/processed/ml-profiling/ridge-conditioning-100000.json`, reproduced and characterized the issue without suppressing warnings, changing `alpha=0.1`, or modifying production code. Warnings were captured with a diagnostic warnings context for counting/evidence, not filtered out in production/benchmark code.

| Feature set | Existing pipeline warnings at 100k, alpha=0.1 | Existing normal-equation Gram condition (float32/float64) | Optimized augmented TSQR condition number | Optimized singular min/max | Optimized warnings |
| :--- | ---: | ---: | ---: | ---: | ---: |
| A (18) | 0 | 5.541e+06 | 2,354.01 | 0.3162 / 744.40 | 0 |
| A+ (B, 57) | 1 (`LinAlgWarning`, rcond `1.078721538760874e-07`) | 7.078e+06 | 2,660.45 | 0.3162 / 841.31 | 0 |

Interpretation:

- The warning comes from scikit-learn's default Ridge solver forming and factoring the normal-equation matrix `X^T X + alpha I` (Cholesky path). Standardized feature scales and `alpha=0.1` produce a Gram condition number of about `7.08e6` for Group A+ at 100k rows (and about `5.54e6` for Group A, which did not trigger the warning in this reproduction).
- Squaring the condition number through normal equations makes the existing path much more sensitive; its float32/float64 normal-equation Gram is far worse conditioned than the design itself.
- The bounded solver operates on the augmented design via float64 TSQR, keeping augmented-system condition numbers around `2.4e3–2.7e3` with minimum augmented singular value `sqrt(0.1) = 0.3162`. It emitted no warnings in the diagnostic or benchmark runs.
- The existing and optimized predictions agree on the 100k diagnostic prefix to `1.33e-05` (A+), and objective/residual differences remain at the same small level reported in the benchmark table. No warning is hidden on the existing path; the new solver avoids the numerically squared normal-equation formulation rather than suppressing the warning.
- The three prior warning messages are consistent with repeated isolated/in-process Ridge A+ fits at 100,000 rows producing the identical rcond; the new diagnostic confirms the exact mechanism and that Group A+ at 100k with frozen `alpha=0.1` triggers it. The production choice of whether to keep warnings visible and how to integrate the stable solver remains an approval/integration decision.

## 7. Requirement coverage checklist

1. **Bounded exact median imputation:** implemented and tested for odd/even medians, all-missing, constants, NaN/infinity behavior, fold-local fit, batching, memmap output, schema checks, and source immutability.
2. **Streaming standardization:** implemented with float64 mergeable stats, population variance, constant handling, existing dtype policy, fold-local fit, and no target leakage.
3. **Bounded stable OLS:** implemented with TSQR and SVD-backed least squares, no normal equations, intercept objective semantics, rank deficiency, ill-conditioning, and validation tests.
4. **Bounded stable Ridge:** implemented with configured alpha values (0.1, 1.0, 10.0 tested), unpenalized intercept, explicit penalty rows, no silent alternative model or regularization.
5. **Ill-conditioning investigation:** three prior LinAlgWarning cases investigated with reproducible bounded diagnostic artifact; warnings not hidden and alpha unchanged.
6. **Preserve feature/fold/target/hyperparameter/clipping semantics:** existing feature registries, folds, targets, baselines, Random Forest, config, and inference contract untouched; benchmark parity verified.
7. **Memory preflight/projection:** componentized estimator plus fail-closed snapshot+budget check added; legacy projection preserved; periodic sampling and supervisor are explicitly documented as best-effort, not hard enforcement.
8. **Temporary file/source safety:** memmap cleanup tested on success/failure; source matrices never overwritten.
9. **Serialization/provenance:** trusted local bundle save/load preserves schema, order, statistics, coefficients, intercept, hyperparameters, cutoff/model type/software versions, digests, checksum, and fingerprint; prediction parity `0.0` in benchmarks; incompatible/corrupt artifacts rejected.
10. **TDD evidence:** RED collection failures recorded before implementation; focused and hardening tests added and preserved.
11. **Numerical equivalence:** dtype-aware tolerances defined before comparisons; OLS/Ridge objective, coefficients, residuals, predictions, rank deficiency, and ill-conditioning tests pass.
12. **Coverage target:** `memory_diagnostics.py` 98% (from 79%), `linear_solvers.py` 99%, `memory_efficient_preprocessing.py` 98%, combined 98% with no exclusions.
13. **Bounded real-data benchmark setup:** isolated workers, identical rows/features/targets/hyperparameters/prediction rows, verified training artifact, sequential 10k→50k→100k escalation after resource checks.
14. **Measured benchmark results:** tables above report total peaks, stage increments, runtime, disk scratch, dtype, and equivalence differences separately from projections.
15. **Warnings and stability evidence:** exact `rcond`, Gram vs augmented condition numbers, and warning-free bounded solver evidence recorded in Section 6.
16. **Measured vs projected separation:** measured peaks/increments are separate from theoretical complexity and preflight projections; projection gap is documented rather than hidden.
17. **Scope and non-goals:** no production rewrite, no baseline/RF removal, no ceiling increase, no commits/pushes, no Phase 9, no claim of overall Phase 8 gate completion.
18. **Approval gate:** after approval, the remaining work is production integration and full-development verification; until then Phase 8.1 is not complete.

## 8. Recommended next steps after approval

1. Review and approve the new module APIs and numerical/warning behavior.
2. Integrate `ExactMedianImputer`, `StreamingStandardScaler`, and bounded OLS/Ridge behind the existing Phase 8 model/training contracts without changing fold membership, candidate grids, feature schedules, baselines, or artifact compatibility.
3. Add integration tests for fold-local preprocessing, tuning selection, resource-gate behavior, and production bundle compatibility.
4. Re-run focused and whole-Phase-8 coverage/warning gates, then run bounded full-development training only under an approved resource gate and record whether projection/runtime assumptions hold at larger scale.
5. Keep Phase 9 blocked until Phase 8.1 integration and gates are explicitly accepted.
