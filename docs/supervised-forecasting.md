# Phase 8: supervised forecasting policy

## Scope and data boundary

Phase 8 compares supervised models for the observed normalized sales during
the `[06:00, 22:00)` selling window. This is fulfilled sales, not latent
demand, and sales during flagged stockout hours remain observed sales. The
pinned source is the FreshRetailNet-50K training file at revision
`01a4be637d72261d180f14a96c3c1aec8c0c1e1e`.

The candidate catalog is frozen from history through May 8, 2024. The three
outer chronological folds are May 9–15, May 16–22, and May 23–29. Predictions
for a target date are emitted before its labels are revealed; a revealed
observation may affect only a later forecast origin. May 30 is an unlabeled
inference target. `eval.parquet` and outcomes after May 29 are not read.
Full-file SHA-256 verification establishes training-file provenance without
using later values in the experiment.

## Frozen design

The exact settings are in [`configs/ml_models.toml`](../configs/ml_models.toml).
Group A contains the 18 Phase 6 registered predictors; Group B contains all 57
in their registered order. Feature columns, target, chronology, model budgets,
and preprocessing are validated against the frozen configuration.

Four models are compared: linear regression, Ridge, Random Forest, and
HistGradientBoosting. Inner-window tuning is performed on the 100-series
sample and uses WAPE, MAE, absolute bias, then candidate order. Development
reuses the sample-selected parameters. Linear models use fold-local median
imputation and scaling; Random Forest uses fold-local imputation and a
deterministic, complete-panel date sample capped at 250,000 rows;
HistGradientBoosting handles missing values natively. Predictions are clipped
at zero, and every serialized model is checksum-verified and checked against
its in-memory predictions.

The run manifest records both frozen configuration hashes, source lineage,
model parameters, row counts, logical table fingerprints, physical checksums,
and resource metrics. Results are staged and atomically published. Reuse of an
existing run requires identical logical output fingerprints and valid stored
physical checksums; fit and runtime timings may vary between attempts.

## Reproduction and verification

From the project root in PowerShell, using the existing `.venv`:

```powershell
.\.venv\Scripts\python.exe scripts\train_ml_models.py --scope sample
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute notebooks\05_machine_learning_forecasting.ipynb --inplace --ExecutePreprocessor.timeout=300
.\.venv\Scripts\python.exe -m pytest --cov --cov-report=term-missing
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
.\.venv\Scripts\python.exe -m pip check
```

The sample artifact and model comparisons are described in the
[measured report](../reports/supervised-forecasting-report.md). The notebook
is a read-only audit of a complete sample artifact; it does not train models
or inspect evaluation data.

## Readiness

The sample path is reproducible and has been verified on the pinned training
data. The development path is **not ready for completion on the current
resource profile**: an attempted 50,000-series run exceeded its configured
2.5 GB process-memory ceiling and was stopped before publication. No complete
development model artifact exists. Do not lower the guard to force a run;
first reduce the fit-time working set or validate a larger-memory execution
profile. XGBoost and LightGBM remain optional and were not installed.
## Phase 8 production integration status

Phase 8 is **COMPLETE WITH DOCUMENTED RESOURCE LIMITATIONS**. The optimized sample and full validation population have been independently verified. Five model/feature combinations completed full-population fitting in all three folds. Group A+ HGB and both forests retain separately labeled deterministic complete-day training subsamples. The frozen 50,000-series validation membership is unchanged. The accepted final champion is Ridge A, alpha 10.0, with 35.4420% WAPE, 3.90% relative improvement over MA7 and 100% forecast coverage. Its final bundle is `data/processed/ml-full-population/development-causal-replay-v1-cf5bd6e68f94/fold-0-A-ridge/model.joblib`, refit on all 3,100,000 eligible observations through May 29. All eight final inference combinations are available. The Group A+ HGB resource limitation and individual-module coverage limitations are accepted. The [consolidated Phase 8 report](../reports/phase-8-final-report.md) records the evidence and the [production integration report](../reports/ml-production-integration-report.md) preserves earlier engineering evidence.
