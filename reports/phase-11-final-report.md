# Phase 11 — intelligent inventory optimization and replenishment

**Completion verdict: COMPLETE.** All required analytical operations, chronological calibration replay, final forecast and recommendation publication, engineering gates and notebook execution completed successfully.

Starting revision `fa6a97f` on `main`, with a clean working tree. Previous Phase 7–10 models and artifacts were retained. The selected point forecasts are Ridge A and LSTM DL-B. Neither model was retrained. The pinned dataset revision is `01a4be637d72261d180f14a96c3c1aec8c0c1e1e`.

## Chronological calibration and uncertainty

The frozen policy uses empirical residual scenarios with cohort support-aware fallback and symmetric finite-rank conformal radii. The model weights, source fingerprints, uncertainty configuration and policy implementation hashes were frozen before accessing calibration outcomes. May 30 predictions for both champions were reproduced with maximum absolute difference **0.0** against the pre-existing inference artifacts. Only after parity was established did the pipeline read the authorized labels. Each subsequent forecast was persisted before revealing that day's training outcome. Historical hourly median reconstruction and observed-sales feature history advanced causally. May 30–June 5 were the only additional outcome dates accessed. June 6 and later outcomes and the sealed evaluation dataset were untouched.

Calibration contains 350,000 daily observations over 50,000 series and seven days, with 700,000 champion predictions. Each model has 350,000 observed-sales residuals and 214,369 fully unflagged proxy residuals. Cohort calibration requires 100 observations, falls back to volume band then global pool, and avoids individual-series intervals. Signed residual quantiles use the empirical nearest rank; 101 midpoint quantiles represent equally weighted demand scenarios. Absolute residuals use rank ceil((n+1)c) for confidence level c, with the lower bound clipped at zero. Forecasts are separate from the labels.

| Model and evaluation view | Nominal coverage | Development prequential coverage | Calibration in-sample coverage | Calibration mean width | Calibration median width | Calibration pinball loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A observed | 80% | 81.4749% | 80.0029% | 1.023590 | 0.975352 | 0.084211 |
| A observed | 90% | 91.2226% | 90.0034% | 1.382177 | 1.273120 | 0.053080 |
| A observed | 95% | 95.9159% | 95.0040% | 1.719079 | 1.511247 | 0.032278 |
| A proxy | 80% | 81.3129% | 80.0032% | 0.969424 | 0.945226 | 0.076696 |
| A proxy | 90% | 90.9040% | 90.0042% | 1.289329 | 1.218529 | 0.047663 |
| A proxy | 95% | 95.6498% | 95.0058% | 1.588419 | 1.477435 | 0.028704 |
| DL-B observed | 80% | 81.4517% | 79.9983% | 1.044869 | 0.975553 | 0.087375 |
| DL-B observed | 90% | 91.1504% | 90.0034% | 1.421283 | 1.235828 | 0.055911 |
| DL-B observed | 95% | 95.8560% | 95.0043% | 1.782959 | 1.524219 | 0.034417 |
| DL-B proxy | 80% | 81.1041% | 80.0041% | 0.951790 | 0.918788 | 0.075392 |
| DL-B proxy | 90% | 90.7649% | 90.0051% | 1.265834 | 1.174500 | 0.047399 |
| DL-B proxy | 95% | 95.5390% | 95.0063% | 1.564887 | 1.443203 | 0.028921 |

The development prequential figures use only earlier residuals after the seven-day warm-up, with 700,000 observed and 424,812 proxy targets. Calibration coverage is measured on the residuals used to fit the thresholds, so it is in-sample diagnostic evidence. Neither result guarantees future coverage. Repeated series and temporal dependence limit exchangeability assumptions. The final uncertainty model for A uses observed residuals; DL-B uses proxy residuals. The proxy remains imperfect.

## Controlled inventory policy comparison

The primary simulation uses daily independent resets with 0.5 normalized usable stock, no incoming supply, shortage cost 3 and surplus cost 1. Each policy uses identical initial inventory, incoming quantities and realized reference demand within each world. The first seven days (May 9–15) are warm-up only; May 16–29 supply 700,000 matched evaluation targets. Fully unflagged days provide 424,812 targets. Costs are dimensionless simulated penalties, with no measured supplier or expiry data. All five policy variants use continuous unconstrained quantities in this reference scenario. Separate typed scenarios handle capacity, minimum/maximum and order increments by cost comparison of feasible candidates.

### Primary fully unflagged proxy world

Common total demand is 411,288.216 normalized units.

| Policy | Fulfilled | Shortage | Surplus | Order | Fill rate % | Shortage frequency % | Simulated total cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MA7 point | 346,687.22 | 64,600.99 | 84,113.60 | 218,394.82 | 84.2930 | 36.1781 | 277,916.58 |
| A point | 355,052.82 | 56,235.39 | 84,293.80 | 226,940.62 | 86.3270 | 34.9912 | 252,999.98 |
| DL-B point | 353,045.03 | 58,243.18 | 76,495.26 | 217,134.29 | 85.8388 | 36.8314 | 251,224.81 |
| A optimized | 378,819.08 | 32,469.14 | 136,020.81 | 302,433.89 | 92.1055 | 21.4318 | 233,428.24 |
| DL-B optimized | 374,756.10 | 36,532.12 | 118,699.24 | 281,049.34 | 91.1176 | 24.2255 | 228,295.60 |

**Provisional policy: DL-B uncertainty-aware optimization.** It has the lowest total simulated cost in the primary proxy scenario. Relative cost change is −9.7646% against A point, −17.8546% against MA7 point, and −2.1988% against A optimized. A optimized attains a higher fill rate and fewer shortages, but leaves more surplus. DL-B optimized wins on cost against A point on all 14 evaluation dates and against A optimized on 11. A 2,000-resample paired date-block percentile range (seed 42) is −11.94% to −7.41% versus A point, and −4.63% to +1.04% versus A optimized. The small number of dependent date blocks makes these exploratory sensitivity ranges. They are insufficient to establish real-world or statistically universal cost savings.

### Demand-world sensitivity

| Reference demand world | MA7 point cost | A point cost | DL-B point cost | A optimized cost | DL-B optimized cost |
| --- | ---: | ---: | ---: | ---: | ---: |
| Recorded fulfilled sales | 488,322.81 | 447,431.36 | 442,281.18 | 401,226.46 | 400,812.71 |
| Fully unflagged proxy | 277,916.58 | 252,999.98 | 251,224.81 | 233,428.24 | 228,295.60 |
| Reconstructed central | 537,423.60 | 493,657.60 | 452,799.26 | 412,564.21 | 386,417.80 |
| Reconstructed lower | 498,945.69 | 456,808.00 | 436,138.96 | 401,252.88 | 389,919.64 |
| Reconstructed upper | 726,203.68 | 680,815.21 | 634,792.64 | 548,800.92 | 515,174.19 |

Reconstructed scenario evaluation may favor DL-B because its training target uses a related reconstruction. The full CSV and [measured report](inventory-optimization-report.md) contain all additive totals, fill rates, shortage frequencies, cohort results, penalty contributions, reference changes and normalized per-target costs. The default observed-sales DL-B optimized fill rate is 91.1547%, with 62,135.398 simulated shortage and 214,406.514 simulated surplus. In the upper reconstruction world its fill rate falls to 85.0756%, reflecting scenario sensitivity.

### Cost-ratio sensitivity on fully unflagged proxy

| Cu:Co | A point cost | DL-B point cost | A optimized cost | DL-B optimized cost |
| --- | ---: | ---: | ---: | ---: |
| 1:1 | 140,529.19 | 134,738.44 | 139,123.20 | 133,705.25 |
| 2:1 | 196,764.58 | 192,981.63 | 194,097.09 | 188,094.89 |
| 3:1 | 252,999.98 | 251,224.81 | 233,428.24 | 228,295.60 |
| 5:1 | 365,470.76 | 367,711.18 | 291,495.52 | 287,943.58 |
| 10:1 | 646,647.73 | 658,927.10 | 384,534.86 | 386,798.70 |

At the 10:1 ratio A optimized is lower cost than DL-B optimized. There is no universally dominant policy across hypothetical cost ratios. Under the 3:1 ratio, starting stock and eligible incoming supply sensitivity is as follows.

| Stock | Incoming | A point cost | DL-B optimized cost |
| ---: | ---: | ---: | ---: |
| 0 | 0 | 263,526.67 | 227,733.86 |
| 0 | 0.5 | 252,999.98 | 228,295.60 |
| 0.5 | 0 | 252,999.98 | 228,295.60 |
| 0.5 | 0.5 | 299,218.14 | 283,122.59 |
| 1 | 0 | 299,218.14 | 283,122.59 |
| 1 | 0.5 | 424,091.73 | 412,381.69 |

Equal eligible inventory positions produce equivalent results, as required by the single-period model. Increasing starting stock beyond demand requirements can increase modeled surplus penalties.

### Cohorts and uncertainty sensitivity

For DL-B optimized on unflagged proxy days, historical-cohort mean 90% interval width ranged from 0.6875 to 3.5702 normalized units. The low-volume/low-exposure cohort had cost 0.3111 per target and width 0.6875; the high-volume/medium-exposure cohort had cost 1.6406 and width 3.5702. These are cohort-level comparisons and volume itself contributes to absolute uncertainty and cost. High-volume/high-exposure has only 24 targets, so its 2.4891 cost per target is especially uncertain. Days following insufficient reconstruction support had 492 targets and 1.5348 cost per target versus 0.5362 for 424,320 supported targets. Weekend cost per target was 0.6560 versus weekday 0.4891, with fill rates 88.4798% and 92.5418%. Product category 4, the largest group (103,028 targets), had cost 0.5062 per target and fill rate 94.0725%; category 16 had 51,219 targets, cost 0.3605 and fill rate 95.7594%. The full cohort tables remain available for review.

## June 6 calibrated inference and recommendations

Both frozen champions generated predictions for the same 50,000 series, for 100,000 unlabeled forecasts and reference recommendations. History cutoff is June 5 and model training cutoff remains May 29. Quantiles are finite, nonnegative and ordered; recommendations are feasible under the reference scenario. The 90% mean interval widths are 1.362866 for A and 1.262755 for DL-B. Each model uses specific cohort support for 49,992 forecasts and volume fallback for eight forecasts. No population fallback was required in the final reference set.

| Model | Mean point forecast | Mean order | Expected shortage | Expected surplus | Estimated shortage probability | Expected cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 0.927724 | 0.648828 | 0.073087 | 0.313503 | 23.5614% | 0.532765 |
| DL-B | 0.978906 | 0.621534 | 0.070034 | 0.285260 | 23.6530% | 0.495364 |

These are model scenario means, not realized costs or measured stock availability. For illustration, store 0/product 4 Ridge A's point estimate is 2.382887, with 90% interval 0.037166–4.728608. The reference inventory position is 0.5 and suggested order is 2.400455, giving available stock 2.900455. The typed planner supports eligible incoming stock, volume constraints and custom cost settings without modifying the forecast.

## Resource and provenance evidence

| Supervised operation | Duration seconds | Sampled process-tree peak bytes |
| --- | ---: | ---: |
| Frozen 100-series simulation | 25.281 | 536,997,888 |
| Full-population simulation | 66.266 | 649,220,096 |
| Chronological calibration replay | 243.781 | 1,157,386,240 |
| Final calibrated recommendation publication | 14.907 | 810,037,248 |

All supervisors returned exit code zero, complete accounting and no kill reason. The fixed 2,500,000,000-byte process-tree ceiling and available-RAM preflight were preserved. No model was retrained. Generated outputs reside under `data/processed/inventory-v1/`: `simulation-sample/`, `simulation-development/`, `calibration/`, `final/` and `frozen-calibration.json`. The final recommendation checksum is `6210cf6b712b6f89869f10d24b4e91a1474fc6469a14ded50fa2db6ed74a8bbe`. The calibration and recommendation manifests preserve model, source, configuration and membership fingerprints, historical boundaries and output checksums. Prior artifacts remain unchanged.

The supplemental `execution-manifest.json` records all artifact manifest fingerprints, dataset revision and training source checksum, exact model versions, reconstruction provenance, seed, configuration, software versions, row counts and supervised measurements. Its SHA-256 is `bd1f4dcfd15646d20f4a6c468a6e7a8d0ef28758454b5e431526391ffc4d333c`. All four published artifact directories passed independent checksum verification. The typed planner interface was added after calibration as a consumer of the unchanged verified policy artifacts.

## Quality gates and limitations

The explicit full-population training-only artifact integration test passed in 3.92 seconds. It verifies exact forecast membership, unique keys, date cutoffs, ordered quantiles, no labels in inference, nonnegative orders and conservation of demand and costs. The full offline regression run passed 299 tests, with 13 marked real-data tests excluded, in 347.02 seconds. One subsequent typed-planner test passed in 5.65 seconds with coverage appended on unchanged production code. An initial focused RED run showed the missing inventory package, and focused tests subsequently verified the analytical optimum, feasible lot choices and residual rank. The intermediate exact equality assertion for floating-point aggregated conservation was corrected to a numerical tolerance of 1e-12. No production coverage exclusions were added.

| Coverage gate | Required | Measured | Status |
| --- | ---: | ---: | --- |
| Overall statements | 93% | 94.96% | Pass |
| Overall branches | 80% | 86.27% | Pass |
| Overall combined | 90% | 92.86% | Pass |
| Optimization package | 90% | 94.51% | Pass |
| Reconstruction package | 90% | 93.77% | Pass |
| Existing supervised ML aggregate | 90% | 90.74% | Pass |
| Deep learning package | 90% | 96.63% | Pass |

The [executed notebook](../notebooks/08_intelligent_inventory_optimization.ipynb) completed all seven code cells in a fresh kernel with zero error outputs. Ruff lint and formatting (177 files), pip check and Git diff checks passed. The final Git status is `main...origin/main` at `fa6a97f`, with uncommitted Phase 11 configuration, package, scripts, tests, documentation and notebook. Generated outputs remain Git-ignored. No commit, push, deployment or Phase 12 work was performed.

The single-period reset assumes all eligible incoming supply is available before 06:00. No sequence of real receipts, expiry, physical inventory, supplier reliability, real costs or disposal constraints is available. Simulated surplus is not actual food waste. Reconstructed demand is an estimate. Forecast uncertainty and paired simulation evidence remain contingent on observed proxies, temporal dependence, and scenario inputs. Future calibrated coverage and operational benefit require independent locked evaluation and operational measurements.

Recommended commit message: `feat: calibrate forecast uncertainty and implement inventory replenishment optimization`.
