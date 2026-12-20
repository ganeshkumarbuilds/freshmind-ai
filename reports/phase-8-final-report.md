# Phase 8 supervised forecasting — consolidated engineering report

## Status

**COMPLETE WITH DOCUMENTED RESOURCE LIMITATIONS.** The entire frozen 50,000-series validation population was scored for all eight supervised combinations. Five required model/feature combinations completed full-population training in every validation fold and were refit on all 3,100,000 eligible training rows. The Group A+ histogram gradient boosting combination exceeded the conservative memory projection and retains the accepted, separately labeled training-subsample alternative. Random Forest retains its frozen bounded training policy. The accepted individual-module coverage limitations do not affect the achieved aggregate gates. The selected overall and Group A champion is full-population Ridge A. Final unlabeled inference covers all eight combinations and 50,000 series.

The starting commit is `e75d186`. The pinned FreshRetailNet-50K revision remains `01a4be637d72261d180f14a96c3c1aec8c0c1e1e`. March 28–May 8 establishes initial history. The three frozen seven-day validation folds cover May 9–29. All reported sales are normalized fulfilled sales in the 16-hour selling window. May 30 is unlabeled inference only.

## Production architecture and numerical contract

Group A contains 18 historical sales/calendar predictors. Group A+ (configuration B) contains the complete 57-column registered feature set. Fold-local bounded median imputation and streaming standardization feed float64 TSQR/SVD OLS and Ridge. All frozen Ridge alphas 0.1, 1 and 10 are tested. Random Forest uses bounded exact median imputation with the original hyperparameters. Histogram gradient boosting preserves native missing values and disables random early stopping. Selected columns use bounded float32 disk-backed matrices; prediction batches preserve ordering and nonnegative clipping.

Fit workers read checksum-verified arrays, fit one model at a time with native thread limits, and publish only verified model checkpoints. Prediction and scoring checkpoints include input hashes, model/feature identity and output schema. Resumption replays chronological observations and accumulates scores once. Tests cover interruption, checksum corruption, prediction replay, atomic publication and date boundaries. The parent closes and reopens mapped feature storage between development fits to release resident pages.

The process-tree ceiling remains 2,500,000,000 bytes, with 2.25 GB supervisory soft-stop and 2.5 GB available-RAM preflight. Linear projections explicitly reserve worker startup, both potential input residences, bounded median/transform/solver workspaces, serialization and margin. Native tree projections retain the conservative six-times-input reserve. Periodic monitoring is best effort; it cannot detect every instantaneous native allocation.

## Progressive resource validation

The following tests used complete days spread across the verified initial prefix, with 57 float32 predictors. These are measured tree-RSS peaks and separately calculated projections.

| Model | Rows | Input bytes | Projected bytes | Sampled peak bytes |
|---|---:|---:|---:|---:|
| Ridge | 250,000 | 57,000,000 | 1,012,308,666 | 616,759,296 |
| HGB | 250,000 | 57,000,000 | 1,220,686,848 | 822,673,408 |
| Ridge | 500,000 | 114,000,000 | 1,236,403,258 | 767,594,496 |
| HGB | 500,000 | 114,000,000 | 1,661,858,560 | 1,089,904,640 |

An earlier first-five-day HGB probe encountered a native binning `ValueError` when a lag column was entirely missing. The spaced-day probe retains the original feature semantics and succeeded without changing HGB settings.

## Sample regression

Run `sample-4060d1e90263-dd7815cc2cfa-cc7b05bb48c2-6706832db892-a82aa51aefb4` produced 16,800 validation predictions and 800 unlabeled inference predictions. The integration test passed in 221.36 s, the run took 218.81 s, and the maximum sampled outer/final fitting tree RSS was 418,402,304 bytes. All 78 artifact checksums verified. Compared with the previously optimized sample, the predicted values, key ordering, clipping and chosen hyperparameters were identical (maximum prediction difference 0). Earlier original-to-optimized sample differences were within approximately 0.000039, with tree predictions unchanged.

## Development validation — measured training-subsample benchmark

The first supervised development attempt ran 623.72 s and observed 1,715,335,168 bytes peak sampled tree RSS. It stopped when an optional forest fit could not pass the conservative projection. The resumed execution reused 22 verified fit checkpoints, completed the remaining two outer fits, and generated all 168 model-date validation units. Its supervisor reported 2,364.05 s and peak sampled tree RSS 1,772,969,984 bytes, with final-stage projection rejection at 2,739,597,133 bytes. Neither execution exceeded the authorized measured ceiling. Completed validation predictions were recovered atomically into `data/processed/ml-v1/development-recovered-validation-v1`.

All 8,400,000 predictions align with the frozen 1,050,000 validation keys, with 100% coverage for every model/feature combination. Independent streaming reconciliation verified 168 model-date units, all 256 published cohort metric rows and direct pooled NumPy error calculations. Both the models and predictions are checksummed, with 53 physical artifacts in the recovered manifest. Recovered duplicate prediction checkpoints agreed exactly. No evaluation or reserved outcomes were read.

| Model | Group | Fold 1 fitted rows | Fold 2 fitted rows | Fold 3 fitted rows |
|---|---|---:|---:|---:|
| OLS | A | 2,000,000 | 1,200,000 | 300,000 |
| Ridge | A | 2,000,000 | 1,200,000 | 300,000 |
| HGB | A | 800,000 | 450,000 | 100,000 |
| RF | A | 250,000 | 250,000 | 100,000 |
| OLS | A+ | 650,000 | 400,000 | 100,000 |
| Ridge | A+ | 650,000 | 400,000 | 100,000 |
| HGB | A+ | 250,000 | 150,000 | 500,000 |
| RF | A+ | 250,000 | 150,000 | 250,000 |

Eligible full-population training rows were 2,050,000, 2,400,000 and 2,750,000 across the three folds. The reduced training samples do not change membership or pooled feature construction. They do not establish the full-population training requirement.

| Model | Group | WAPE % | MAE | RMSE | MAPE % | Bias | Clipped |
|---|---|---:|---:|---:|---:|---:|---:|
| RF | A+ | 35.9120 | 0.358411 | 0.681760 | 52.5527 | -0.088704 | 0 |
| RF | A | 36.3051 | 0.362335 | 0.699467 | 53.0961 | -0.076865 | 0 |
| HGB | A+ | 36.5221 | 0.364501 | 0.714329 | 53.4159 | -0.085862 | 0 |
| Ridge | A | 36.5971 | 0.365249 | 0.645321 | 60.9161 | 0.043667 | 1,703 |
| OLS | A | 36.5980 | 0.365258 | 0.645324 | 60.9197 | 0.043692 | 1,704 |
| MA7 | Baseline | 36.8821 | 0.368094 | 0.672385 | 56.9166 | -0.009352 | 0 |
| HGB | A | 37.7672 | 0.376926 | 0.827758 | 55.7027 | -0.025741 | 3 |
| MA28 | Baseline | 38.7961 | 0.387195 | 0.749524 | 57.7295 | -0.049385 | 0 |
| Ridge | A+ | 41.0199 | 0.409389 | 0.704699 | 57.6206 | -0.151595 | 40,156 |
| OLS | A+ | 41.0355 | 0.409545 | 0.704843 | 57.6394 | -0.151862 | 40,444 |
| Seasonal naive | Baseline | 44.1828 | 0.440956 | 0.755490 | 67.2064 | -0.020253 | 0 |
| Persistence | Baseline | 44.7349 | 0.446466 | 0.829852 | 68.9239 | -0.000654 | 0 |

The historical training-subsample champion was RF A+, improving WAPE by 0.9701 percentage points (approximately 2.63% relative) against MA7. The best Group A candidate in that benchmark was RF A. These choices apply to the measured subsampled training policies and validation period. The subsequent full-population comparison below selects Ridge A. The RF A+ WAPE is 34.2091% on 625,549 unflagged targets, 32.9767% on 390,605 partially flagged targets and 1,297.1272% on 33,846 fully flagged targets. Very low actual volume in fully flagged windows makes WAPE unstable; MAE is 0.708403 for that cohort. The zero-sales cohort has 39,942 observations; WAPE is undefined and MAE is 0.634602. Weekday/weekend WAPE is 34.6704%/38.1629%. Per-fold and cohort metrics are in the recovered artifact and independent cohort CSV.

## Descriptive model diagnostics

The independently reconstructed historical-volume groups use frozen Phase 7 thresholds (0.48190476 and 0.78095238 mean normalized sales per day). RF A+ WAPE is 44.7871% for 349,986 low-volume targets, 40.6712% for 350,427 middle-volume targets and 31.8008% for 349,587 high-volume targets. MAE increases with volume (0.225287, 0.264564 and 0.585761 respectively). The signed bias becomes more negative from low to high volume. The complete additional cohort output is `.cache/phase8-development-cohorts.csv`.

On the first 100 lexicographically ordered development series (2,100 targets per candidate), RF A+ residual p10/median/p90 are -0.68888/-0.03844/0.41268 normalized units, with 46.05% overforecasting and 53.95% underforecasting. The corresponding RF A residuals are -0.65231/-0.02841/0.43799. Fold 3 RF A+ impurity importances are highest for seven-day sales mean (0.47760), 28-day mean (0.17857) and previous-day sales (0.16651). OLS A standardized coefficient magnitudes are highest for seven-day mean (0.44944), previous-day sales (0.36396) and fourteen-day lag (0.13049). OLS A+ has its largest coefficients on product seven-day mean, 28-day mean sales and seven-day mean sales. Correlated features can redistribute coefficients; these descriptive importances are not causal measures.

The bounded sample diagnostic run calculated training/inner-validation/outer-validation WAPE, fixed-seed permutation importance and final standardized coefficients using existing serialized models without any refitting or tuning. The full descriptive sample table is in `.cache/phase8-sample-diagnostics.md`. The fresh-kernel notebook ran successfully against the latest verified sample, with all four code cells completed.

## Full-population and final inference readiness

A supervised attempt to rebuild the full causal input artifact for a lower-residency worker timed out after 5,084.55 seconds, with a sampled peak of 1,985,216,512 bytes. It verified May 9 and 10 feature hashes before termination. The 21 authorized raw date partitions survived. No full-population refit is claimed. The preserved validation artifact remains usable independently of that failure. The first final preparation verified every completed day and reconciled May 29 against the pinned raw training input. It stopped on a NumPy integer JSON serialization error before model fitting (525.73 seconds, peak sampled tree RSS 1,164,177,408 bytes). The correction converts offsets to Python integers and atomically persists verified prepared inputs before fitting.

The final champion-specific fallback successfully refit Random Forest A and A+ using five evenly spaced complete training days (250,000 rows per model) through May 29. The supervised retry completed in 794.80 seconds (exit 0), maximum sampled process-tree RSS 1,135,902,720 bytes. Group A fit took 51.44 seconds (sampled peak 759,484,416 bytes), Group A+ 226.47 seconds (sampled peak 942,465,024 bytes). Both use the frozen selected final hyperparameters. `data/processed/ml-v1/development-champion-inputs-v1` preserves the verified preparation; `development-champion-inference-v1` contains both serialized models, 50,000 feature rows and 100,000 unlabeled May 30 predictions. All six output hashes passed, all business keys were unique and aligned, predictions were finite and nonnegative, and predictions and clipping flags were exactly reproduced after reloading both models. Zero predictions required clipping. The Group A forecast range is 0.077005–24.710175 (mean 0.863681); Group A+ is 0.152937–24.710303 (mean 0.873410). No May 30 outcomes exist in the artifact. The complete-day subsample final fits are not full-population final models.

The revised causal replay then reused the verified date partitions and atomically checkpointed each day. It completed all 21 dates in 1,363.94 seconds, with sampled process-tree peak 1,176,129,536 bytes and exit 0. Each validation predictor fingerprint matched the issued forecast checkpoint. `data/processed/ml-v1/development-causal-replay-v1` contains 3,100,000 predictor rows, 3,100,000 labels, 3,100,000 scoring metadata rows and 50,000 unlabeled inference feature rows. All six physical checksums passed. The initial automatic approval conflict was resolved by the user's subsequent explicit chat authorization, allowing the direct disk-only refit path to execute. The verified input replay and prior artifacts were preserved.

## Full-population validation and final model selection

The approved refit path prepares a selected-column float32 disk mapping for each chronological fold, closes the parent mapping before worker launch, and passes only checksum-verified file references. Bounded linear projections reserve one input residency and the actual median/transform/solver workspaces plus overhead and margin. All 15 full-population validation fits were published. The first run then stalled while reporting progress into an undrained Windows pipe. A focused regression reproduced the failure with 100 KB each of stdout and stderr. Disk-backed supervisor output fixed the failure, 33 focused tests passed, and the final fitting run resumed without repeating the 15 validation fits or the already published final OLS A model. The first run's sampled process-tree peak was 1,467,244,544 bytes. The resumed run took 316.28 seconds with peak 1,445,421,056 bytes and exit 0.

All five full-population combinations had exactly 2,050,000, 2,400,000 and 2,750,000 fitted rows in folds 1, 2 and 3 respectively. Independent NumPy calculations reconciled all 5,250,000 full-population validation predictions, with complete frozen-key alignment and 100% coverage. Group A+ HGB full-population projections on resume were 3,527,659,520, 4,014,896,384 and 4,502,096,384 bytes, exceeding both the conservative 2.25 GB soft stop and the authorized 2.5 GB ceiling. Those fits were not launched. HGB A+ and both forests retain separately labeled training-subsample results; the frozen forest cap is 250,000 rows. No required family was silently removed.

| Model | Group | Training policy | WAPE % | MAE | RMSE | MAPE % | Bias |
|---|---|---|---:|---:|---:|---:|---:|
| Ridge | A | Full population | **35.442035** | 0.353721 | 0.635451 | 56.213467 | 0.011026 |
| OLS | A | Full population | 35.442072 | 0.353721 | 0.635451 | 56.213961 | 0.011032 |
| RF | A+ | Complete-day subsample | 35.912001 | 0.358411 | 0.681760 | 52.552691 | -0.088704 |
| RF | A | Complete-day subsample | 36.305140 | 0.362335 | 0.699467 | 53.096114 | -0.076865 |
| HGB | A+ | Complete-day subsample | 36.522139 | 0.364501 | 0.714329 | 53.415898 | -0.085862 |
| Ridge | A+ | Full population | 36.674418 | 0.366020 | 0.638328 | 61.093952 | 0.043835 |
| OLS | A+ | Full population | 36.675795 | 0.366034 | 0.638338 | 61.098253 | 0.043862 |
| HGB | A | Full population | 36.752721 | 0.366802 | 0.803147 | 56.466425 | -0.003654 |
| MA7 | Baseline | Statistical | 36.882146 | 0.368094 | 0.672385 | 56.916632 | -0.009352 |
| MA28 | Baseline | Statistical | 38.796060 | 0.387195 | 0.749523 | 57.729503 | -0.049385 |
| Seasonal naive | Baseline | Statistical | 44.182845 | 0.440956 | 0.755490 | 67.206421 | -0.020253 |
| Persistence | Baseline | Statistical | 44.734923 | 0.446466 | 0.829852 | 68.923865 | -0.000654 |

Every displayed candidate scored the same 1,050,000 targets. The overall and best Group A champion is full-population Ridge A (frozen alpha 10), with 1.440110 percentage points of WAPE improvement, about 3.90% relative to MA7. The close OLS/Ridge results are descriptive; the frozen WAPE comparison rule selects Ridge. The earlier forest champion remains preserved in the subsample-only benchmark. Full-population fits and final inference units are under `data/processed/ml-full-population/development-causal-replay-v1-cf5bd6e68f94`. The consolidated comparison is `data/processed/ml-full-population/development-comparison-v1`. Its leaderboard, full-population metrics, fit records and predictions are checksum verified.

All five full-population model combinations were refit on 3,100,000 rows through May 29 and released 50,000 May 30 forecasts each. HGB A+ was refit on 950,000 complete-day subsampled rows (projected 2,235,112,960 bytes, measured peak 1,350,078,464 bytes); the two verified RF finals retain 250,000 rows each. The consolidated inference artifact contains 400,000 forecasts, eight model/feature combinations for every frozen series, with unique keys, finite nonnegative predictions and exact prediction/clipping parity after reloading all eight bundles. Final full-population Ridge A produced 68 clipped rows, range 0–26.950309 normalized units. Final fitted metadata records the cutoff May 29 and actual row counts; no May 30 labels were read. This completes the eligible full-population and fallback inference requirements. The one outstanding required full-population combination remains HGB A+.

### Full-population champion diagnostics

| Ridge A cohort | Targets | WAPE % | MAE | Signed bias |
|---|---:|---:|---:|---:|
| Fold 1 | 350,000 | 38.083914 | 0.375900 | 0.017177 |
| Fold 2 | 350,000 | 34.567572 | 0.347383 | 0.005717 |
| Fold 3 | 350,000 | 33.716844 | 0.337880 | 0.010183 |
| Fully unflagged | 625,549 | 34.043675 | 0.326455 | 0.020062 |
| Partially flagged | 390,605 | 31.866204 | 0.364035 | -0.065846 |
| Fully flagged | 33,846 | 1,352.461001 | 0.738623 | 0.731165 |
| Zero observed sales | 39,942 | Undefined | 0.658647 | 0.658647 |
| Nonzero observed sales | 1,010,058 | 32.931589 | 0.341663 | -0.014584 |
| Weekday | 750,000 | 36.457476 | 0.328300 | 0.033227 |
| Weekend | 300,000 | 33.601199 | 0.417272 | -0.044476 |
| Low historical volume | 349,986 | 46.120569 | 0.231994 | -0.024957 |
| Middle historical volume | 350,427 | 40.955748 | 0.266415 | 0.003758 |
| High historical volume | 349,587 | 30.570682 | 0.563102 | 0.054335 |

The full-population champion shows a small positive pooled bias and materially lower WAPE as historical volume increases, with larger absolute errors at higher volume. Extremely small actual volume makes the fully flagged cohort WAPE unsuitable for comparing latent demand. All scores remain observed sales metrics. The full-population volume cohort calculations are in `.cache/phase8-full-population-volume.csv`.

For a fixed first-100-series diagnostic subset of fold 3, Ridge A training-history WAPE is 39.0798%, held-out WAPE 35.5590%, and signed residual p10/median/p90 -0.46798/-0.00083/0.56406. The largest permutation MAE increases are seven-day sales mean (0.23437), previous-day lag (0.04892) and seven-day lag (0.03041). The largest standardized coefficients are seven-day mean (+0.52567), previous-day lag (+0.23656), seven-day lag (+0.12884), fourteen-day lag (+0.08547) and weekend (+0.08479). Full-population HGB A training-history/held-out subset WAPE is 36.6758%/36.0726%; its leading permutation features are seven-day mean (0.21930), 28-day mean (0.08333) and weekday (0.04549). These are descriptive diagnostics, not causal estimates or model-tuning inputs.

## Engineering verification

The final consolidated offline suite after the supervisor-output correction passed 270 tests, 9 deselected, in 555.25 seconds, exit 0. Statement coverage 94.28%, branch coverage 86.03% and combined coverage 92.21% meet the respective 93%/80%/90% gates. Weighted new ML-module combined coverage is 90.74%. Individual modules below 90% are the model factory (87.76%) and production orchestration (78.93%); the worker is 91.60% and checkpoints 94.74%. Remaining branches include resource-restricted development orchestration and several defensive errors. Earlier RED tests captured missing model-specific projection, original non-bounded factory behavior and the undrained supervisor pipe. No exclusions or coverage configuration changes were introduced. The sample integration passed; raw/evaluation integration tests outside the approved dates were excluded. The final fresh-kernel notebook passed all five code cells, including the full-population leaderboard and 400,000 unlabeled predictions. Ruff lint, formatting (127 files), pip check and Git diff check passed. Two identified abandoned scratch directories were removed after verifying their paths; the date partitions and durable checkpoints remain as provenance. Artifacts and coverage output remain Git-ignored. No commit or push was made.

## Final verdict and reproduction

Phase 8 closure status: **COMPLETE WITH DOCUMENTED RESOURCE LIMITATIONS**, accepted by the project owner after review. Five of six originally requested full-population model/feature combinations met full-population training. The owner accepts the verified complete-day Group A+ HGB alternative in place of full-population fitting because its projected memory exceeds the frozen resource gate in every validation fold. Its training counts remain explicitly labeled, as do both capped Random Forest configurations. The owner also accepts individual factory and orchestration coverage of 87.76% and 78.93%, respectively, given the passing aggregate coverage gates. All eight combinations have frozen-population validation results and final unlabeled inference. No further training is required for Phase 8 closure. Phase 9 has not started.

The confirmed champion is Ridge Regression, Group A, full-population training, alpha 10.0, WAPE 35.4420%, 3.90% relative improvement over MA7 and 100% forecast coverage. Its authoritative final bundle is `data/processed/ml-full-population/development-causal-replay-v1-cf5bd6e68f94/fold-0-A-ridge/model.joblib`, with `model.json` and `manifest.json` in the same directory. The unit manifest declares fold 0, and model metadata declares `fold=final`, `training_policy=full_population`, `fitted_training_rows=3100000`, `eligible_training_rows=3100000` and `training_cutoff=2024-05-29`. The artifact SHA-256 is `5075c0eb45f6ec345bc7e2280a9be74e8358c635f8e2550186d2bca7972cb8fb`. The numbered outer-fold Ridge checkpoints and historical Random Forest subsample champion bundles remain preserved as distinct artifacts.

Lightweight closure verification independently loaded the checksum-verified final estimator and confirmed its fitted `training_rows_` attribute is 3,100,000 and `alpha_` is 10.0. The final unit's three physical checksums, consolidated comparison's four checksums and causal replay's six checksums passed. All 50,000 final champion predictions and clipping flags reproduced exactly after loading the bundle; the 400,000 consolidated inference rows have unique model/feature/series/date keys and finite nonnegative forecasts. The exact relative WAPE improvement is 3.904627% and the validation WAPE is 35.4420354936009%. Git diff check passed. No additional training was performed at closure.

The verified artifacts can be inspected without retraining using the executed notebook and the CSV/manifest outputs. For reproduction, `scripts/refit_ml_population.py data/processed/ml-v1/development-causal-replay-v1 --resume data/processed/ml-full-population/development-causal-replay-v1-cf5bd6e68f94` verifies and reuses published model units. The resource gates and explicit development authorization must still apply. The comparison script consumes those verified units and the causal replay, and publishes a separately named version; existing published summaries are preserved. The original sample, recovered development validation, complete replay, full-population units and consolidated comparison remain separate local artifacts. The latest Git commit is still `e75d186`.

See the [supervised forecasting policy](../docs/supervised-forecasting.md) and historical [production integration evidence](ml-production-integration-report.md). Validation forecasts and May 30 unlabeled inference remain separately published and verified.
