# Phase 9 — stockout-aware hidden demand reconstruction

**Completion verdict: COMPLETE.** Full-population reconstruction, matched A/B/C evaluation, final refits, unlabeled inference, notebook execution and all required aggregate quality gates passed. The research evidence for improved demand forecasting remains inconclusive.

Starting revision `aa1e6c0` on `main`. Phase 8 files and all existing artifacts were retained. No commit, push, deployment or Phase 10 work was performed. Only the authorized historical prefix through May 29, 2024, was read. May 30 was used exclusively as an unlabeled prediction date.

## Reconstruction and synthetic validation

Three deterministic approaches were evaluated on the frozen 100-series membership with full historical pooled context. Historical median, scaled hierarchical fallback and weekday-contextual reconstruction use eligible previous unflagged selling hours. Selection uses chronological synthetic masking May 2–8 and pooled WAPE, followed by MAE and method order. Median had the lowest synthetic WAPE, 71.3048%, compared with 76.1511% for no reconstruction, 71.4336% for hierarchy and 85.3970% for contextual reconstruction. The common synthetic sample contains 1,042 targets. Median MAE was 0.052315, RMSE 0.105006, signed bias −0.021164 and empirical interval coverage 78.3109%. The supplemental synthetic diagnostics reproduce the initial WAPE and include severity, historical volume, support and reconstruction coverage cohorts.

The median increased masked sales on 28.89% of synthetic targets. Positive quarter-retained and half-retained targets had WAPE 55.3933% and 43.0905% respectively. The zero-retained cohort includes genuine zero proxy observations, and had 110.5109% WAPE. Historical low, medium and high volume groups had 74.1379%, 79.2705% and 60.3503% WAPE respectively. Only four masked targets had low historical hourly support, so that cohort is too small to support strong conclusions. High-volume proxy interval coverage was 47.2222%, compared with 88.9764% in low volume. These differences illustrate why the empirical ranges should not be treated as calibrated intervals.

| Quantity | Measured value |
| --- | ---: |
| Hourly selling-window records | 50,400,000 |
| Daily records, including March 28 history | 3,150,000 |
| Observed fulfilled sales | 2,876,206.701 |
| Central reconstructed demand | 3,171,742.121 |
| Estimated lost demand | 295,535.420 |
| Lower scenario total | 2,984,205.317 |
| Upper scenario total | 3,599,993.206 |
| Flagged hours | 10,466,078 |
| Hours with positive estimated lost demand | 2,384,189 |
| Supported median flagged hours | 9,240,654 |
| Insufficient-support flagged hours | 1,225,424 |
| Unflagged hours preserved | 39,933,922 |
| Daily records with positive estimated lost demand | 710,503 |
| Maximum daily estimated lost demand | 25.450 |

Independent row-group reconciliation verified all hourly-to-daily quantities, finite/nonnegative outputs, ordered scenarios, unchanged unflagged sales, key ordering and historical cutoffs. Input daily fulfilled-sales totals were independently reconciled to the existing Phase 8 replay. The sample/full training-only integration check passed, including exact daily equivalence for the frozen 100 series. Central reconstruction totals are 10.28% higher than recorded fulfilled sales. Those normalized quantities are estimates and cannot be converted into actual lost sales or revenue.

## Fixed-configuration A/B/C forecasting

All experiments use Ridge alpha 10.0 with the frozen 50,000 series and three seven-day folds. A is the existing full-population observed-sales Group A reference. B uses reconstructed daily history and target with the same 18 Group A features. C uses the reconstructed target and all 57 eligible Group A+ features. Fold-local preprocessing and the bounded solver are reused. Sample fits used 4,100, 4,800, 5,500 and 6,200 observations; all 12 completed before full-population fitting. Pooled historical feature context was retained.

| Experiment | All WAPE % | Unflagged proxy WAPE % | All MAE | All RMSE | All bias | Coverage % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 35.4420 | 34.0437 | 0.353721 | 0.635451 | 0.011026 | 100 |
| B | 37.1048 | 34.1280 | 0.370316 | 0.669361 | 0.084293 | 100 |
| C | 38.8493 | 35.6447 | 0.387726 | 0.684197 | 0.112208 | 100 |

The all-target denominator is 1,047,927.656 fulfilled units over 1,050,000 targets per experiment. The unflagged proxy denominator is 599,857.494 over 625,549 targets per experiment. B has proxy WAPE 0.0843 percentage points above A, while C is 1.6011 points above A. B has lower proxy RMSE (0.533594 versus A's 0.544096), but higher signed bias (0.063130 versus 0.020062). B is the provisional demand-aware candidate under the coverage, proxy WAPE, absolute bias selection rule. Evidence that demand-aware reconstruction improves forecasting is inconclusive. The observed-sales champion remains the Phase 8 full-population A Ridge model. A exactly reproduces the prior pooled WAPE and maintains the previously reported 3.90% relative improvement over MA7.

| Fold | A all WAPE % | B all WAPE % | C all WAPE % | A proxy WAPE % | B proxy WAPE % | C proxy WAPE % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| May 9–15 | 38.0839 | 40.7812 | 45.4677 | 35.9601 | 36.5336 | 41.5140 |
| May 16–22 | 34.5676 | 35.6253 | 35.7371 | 34.0234 | 33.9409 | 33.7277 |
| May 23–29 | 33.7168 | 34.9675 | 35.4515 | 32.3296 | 32.1335 | 32.2005 |

B and C reduced proxy WAPE in folds 2 and 3, but their first-fold deterioration outweighed those gains. High prior stockout exposure (30,544 targets) had fulfilled-sales WAPE 45.8640%, 60.0673%, and 64.9789% for A/B/C respectively. Low exposure had 33.7973%, 34.3558%, 35.9432%. Partial stockout days had 31.8662%, 33.7923%, 35.3841%. Fully flagged days have only 1,848.440 fulfilled units across 33,846 targets, making WAPE large and difficult to interpret as latent-demand accuracy. Forecasting higher demand on genuine stockout days may be plausible, but the actual latent outcome is unavailable. The complete metrics CSV includes per-fold, zero/nonzero, calendar, category, volume, support, fallback, exposure, counts, denominators, nonzero-only MAPE, relative and percentage-point differences. Aggregate ratios use pooled error totals.

## Fits and resource evidence

| Unit | Fitted rows | Sampled peak worker-tree bytes | Worker seconds |
| --- | ---: | ---: | ---: |
| B fold 1 | 2,050,000 | 539,844,608 | 7.188 |
| C fold 1 | 2,050,000 | 932,696,064 | 19.297 |
| B fold 2 | 2,400,000 | 629,506,048 | 7.640 |
| C fold 2 | 2,400,000 | 1,030,922,240 | 19.750 |
| B fold 3 | 2,750,000 | 667,324,416 | 9.563 |
| C fold 3 | 2,750,000 | 1,116,188,672 | 26.797 |
| B final | 3,100,000 | 682,954,752 | 11.328 |
| C final | 3,100,000 | 1,187,401,728 | 24.782 |

A's verified full-population folds and final refit are reused from Phase 8. Final B/C are distinct serialized refits through May 29. Their serialization prediction parity was checked during publication. The 150,000 May 30 forecasts contain 50,000 unique keys per experiment, complete membership, finite nonnegative predictions, model and reconstruction versions, feature schema, training/history cutoff and historical support. No target labels are present.

| Supervised operation | Runtime seconds | Sampled process-tree peak bytes |
| --- | ---: | ---: |
| Sample reconstruction (source arrays reused) | 21.907 | 778,612,736 |
| Full reconstruction | 95.890 | 1,074,688,000 |
| Full pooled feature replay plus sample A/B/C | 120.657 | 641,601,536 |
| Full B/C fit and prediction | 162.406 | 1,283,395,584 |
| Full reconciliation, scoring and supplemental synthetic diagnostics | 47.625 | 844,947,456 |

All supervised operations returned exit code zero with complete resource accounting and no kill reason. The 2,500,000,000-byte RSS and available-RAM preflight were retained. Model fits ran sequentially. No training subsample replaced a full-population requirement.

## Artifacts and verification

Paths are relative to `data/processed/reconstruction-v1/`.

- `source-arrays-v1/` — verified training-prefix daily hourly arrays and frozen membership.
- `sample-2f3e5fabb1-94e951c371/` and `development-2f3e5fabb1-94e951c371/` — hourly/daily Parquet, synthetic metrics and physical checksum manifests.
- `synthetic-diagnostics-v2/` — supplemental masking cohorts and selection reconciliation.
- `features-development-2f3e5fabb1-94e951c371/` — 3,100,000 causal predictor/label rows and 50,000 unlabeled inference features.
- `forecast-sample-features-development-2f3e5fabb1-94e951c371/` — sample fit units.
- `forecast-development-features-development-2f3e5fabb1-94e951c371/` — eight B/C fold/final model bundles and predictions.
- `forecast-development-features-development-2f3e5fabb1-94e951c371/evaluation/` — common-target metrics, 150,000 unlabeled May 30 predictions and references to all twelve A/B/C fit units.

The earlier sample artifact remains preserved. Supplemental diagnostics and subsequent source-integrity hardening do not rewrite the published reconstruction. The inference checksum is `bd1f3e32811f41da2f1f71300c589679e83b0a399d42c5f6b41f192daf6e503a`. The executed notebook is [06_hidden_demand_reconstruction.ipynb](../notebooks/06_hidden_demand_reconstruction.ipynb). Its fresh kernel completed successfully.

## Quality verification

Initial offline regression passed 279 tests with 9 real-data tests excluded. The final offline run passed 281 tests with 11 real-data tests excluded in 278.87 seconds. One subsequently added resource projection, disk and supervised worker failure-cleanup test passed separately in 3.99 seconds, with coverage appended on the identical production source. The two explicit Phase 9 training-only integration tests passed in 5.45 seconds. All seven notebook code cells executed with no error outputs. No coverage exclusions or coverage configuration changes were introduced.

| Coverage gate | Required | Measured | Result |
| --- | ---: | ---: | --- |
| Overall statements | 93% | 94.56% | Pass |
| Overall branches | 80% | 85.98% | Pass |
| Overall combined | 90% | 92.44% | Pass |
| Reconstruction package combined | 90% | 93.77% | Pass |
| Existing ML modules combined | 90% | 90.77% | Pass |

Final coverage JSON is `data/processed/reconstruction-v1/coverage-phase9.json`. Ruff lint and formatting, dependency integrity, and Git diff checks passed. Generated reconstruction, model, metric and checkpoint files are ignored by Git. Source and documentation changes remain uncommitted on `main`, based on `aa1e6c0`.

## Scientific limitations

Observed sales are fulfilled sales. True lost demand is unavailable, and the stockout flag does not encode hours of availability within each selling hour. Historical unflagged patterns may be biased toward low-demand periods, and genuine stockouts can correlate with demand spikes. The median's conservative fallback and empirical quartiles cannot resolve this identification problem. Synthetic masking approximates the mechanism. The frozen folds are previously examined development dates, and fully unflagged days are an imperfect proxy. Formal forecasting calibration is deferred. The observed-sales champion and provisional demand-aware candidate are retained for later locked evaluation.

Recommended commit message after acceptance: `feat: implement stockout-aware demand reconstruction and matched Phase 9 forecasts`.
