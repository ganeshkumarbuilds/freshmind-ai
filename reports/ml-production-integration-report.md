# Phase 8.1 production integration

Status: partial completion. The optimized sample published successfully. Full-development readiness is blocked by the conservative resource projection and incomplete checkpoint coverage.

## Implementation and verification

The production factory uses bounded OLS and Ridge, and Random Forest now uses the exact bounded median imputer. Histogram gradient boosting retains native missing values and its frozen hyperparameters. Selected columns are projected into temporary float32 memmaps in batches; Group A+ uses a view. Prediction runs in bounded batches, and validation loads one serialized model at a time. The existing daily additive error components preserve pooled WAPE and the frozen cohort definitions.

The fit worker writes checksum-verified feature and label arrays to temporary disk files and starts a sequential Python subprocess. The worker opens read-only mappings and uses one native computation thread. The supervisor periodically samples the parent and descendant process tree with a 2.25 GB soft limit, below the unchanged 2.5 GB ceiling. It checks the 2.5 GB available-RAM preflight and verifies exit status, accounting completeness and output checksums. Periodic sampling cannot guarantee detection of every instantaneous allocation. Model checkpoints use input file hashes, configuration and lineage, fold and feature identity, parameters and software versions; publication uses a staging directory and atomic rename. Synthetic tests verified model reuse and corruption rejection. Prediction and scoring checkpoint/resume remain unimplemented; tuning fits are replayed. Parent cancellation and transient allocation behavior at full scale have not been validated.

The Random Forest factory test initially failed with the original SimpleImputer, then passed with ExactMedianImputer. The focused worker, factory and pipeline suite passed 34 tests. Existing model configurations and chronological policies remain unchanged.

## Sample regression

Published run `sample-4060d1e90263-dd7815cc2cfa-ff251bc38df3-6706832db892-a82aa51aefb4` under `data/processed/ml-v1`. The authorized integration passed in 239.72 seconds and verified all 78 artifact checksums. The run itself took 236.58 seconds, compared with 95.83 seconds for the earlier sample; process startup and verification increase elapsed time. All 32 outer/final model checkpoints exist. The maximum recorded sampled process-tree RSS for outer/final fitting was 417,849,344 bytes; parent lifetime peak working set was 276,783,104 bytes. Maximum recorded projected bytes were 742,884,736. These are sample measurements.

All 2,100 validation targets, 16,800 predictions, 100 unlabeled inference feature rows and 800 May 30 predictions were published. Prediction keys matched the original sample exactly; all hyperparameter selections and clipping decisions matched. Tree predictions were identical; maximum absolute differences were approximately 0.000010 for OLS and 0.000039 for Ridge. No ranking changed.

| Model | Group | WAPE % | MAE | RMSE | Bias | Coverage % |
|---|---|---:|---:|---:|---:|---:|
| Random Forest | A+ | 35.577267 | 0.372934 | 0.760433 | -0.021055 | 100 |
| HGB | A+ | 35.627140 | 0.373457 | 0.733579 | -0.006774 | 100 |
| Random Forest | A | 35.740508 | 0.374646 | 0.760151 | -0.019025 | 100 |
| HGB | A | 36.224888 | 0.379723 | 0.745222 | -0.024166 | 100 |
| Ridge | A | 36.465022 | 0.382240 | 0.719247 | 0.025241 | 100 |
| Ridge | A+ | 36.484293 | 0.382442 | 0.717133 | 0.029617 | 100 |
| OLS | A | 36.501062 | 0.382618 | 0.719800 | 0.030590 | 100 |
| OLS | A+ | 36.564044 | 0.383278 | 0.718015 | 0.033078 | 100 |
| MA7 | Baseline | 36.846669 | 0.386241 | 0.744553 | -0.002484 | 100 |
| MA28 | Baseline | 38.089100 | 0.399264 | 0.787747 | -0.033007 | 100 |
| Persistence | Baseline | 44.098487 | 0.462257 | 0.899249 | 0.002048 | 100 |
| Seasonal naive | Baseline | 44.546404 | 0.466952 | 0.792612 | -0.015905 | 100 |

The sample champion remains Random Forest A+ (1.2694 percentage points of WAPE improvement relative to sample MA7). The best sample Group A model is Random Forest. Full-development selection is pending. Full MAPE, clipping, fold and cohort details and physical fingerprints are in the published leaderboard, metrics and manifest.

## Full-development gate

The conservative current fit projection reserves 500 MB plus six times feature and label bytes, in addition to measured parent RSS. For the first full Group A+ fold (2,050,000 rows, 57 float32 predictors and one float32 label), even ignoring parent residency this projects 3,353,600,000 bytes. For the final 3,100,000-row fit it projects 4,815,200,000 bytes. Both exceed the 2.25 GB supervisory soft limit and 2.5 GB hard budget. These are calculated bounds under the current projection, not measured full-development peaks. There is no validated tighter bound at this scope; launching these fits would bypass the readiness gate. No full-development training or subsampling fallback was executed.

Full-population worker-native allocation validation and fit/prediction/scoring checkpoint completeness remain outstanding. The sample used the frozen membership and outcomes through May 29 with May 30 unlabeled inference only. Evaluation data was not opened. Existing published artifacts remain preserved.

Reproduction: `.\.venv\Scripts\python -m pytest -m real_data tests/integration/test_ml_pipeline_real_data.py` from the repository root. The optimized version is derived from the source and configuration fingerprints.

## Consolidated quality gate

The offline command `python -m pytest -q --cov --cov-report=term-missing --cov-report=json:.cache/phase81-production.json` passed 260 tests (9 deselected) in 109.88 seconds, exit 0. Statement coverage 87.97%, branch 82.16% and combined 86.52%. The branch gate passed; the statement and combined gates failed. The worker module covered 77.78%, the estimator factory 87.76%, and the production pipeline 41.36% combined, largely because the full artifact-building orchestration lacks an offline end-to-end fixture. Linear solvers 98.98% and bounded preprocessing 98.27%. No coverage exclusions were introduced. Ruff lint, formatting (115 files), pip check and Git diff check passed with exit 0. Checkpoints and coverage JSON are ignored by Git. The notebook was not rerun in this execution. No commit or push was made.
