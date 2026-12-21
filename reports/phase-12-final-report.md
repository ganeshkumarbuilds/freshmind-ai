# Phase 12 — explainable AI, forecast interpretability and decision transparency

**Completion verdict: COMPLETE.** Full-population explanation publication, numerical fidelity and stability diagnostics, typed retrieval, verified reproduction, resource and coverage gates and fresh-kernel notebook execution all passed.

Starting revision `acea44f` on `main`, with a clean working tree. The verified Ridge A observed-sales champion, DL-B provisional demand-aware champion and Phase 11 calibrated inventory recommendations were reused. No model was retrained or reselected. The model training cutoff is May 29, calibration and historical input cutoff June 5, and explanation date June 6, 2024. Only existing eligible historical artifacts and unlabeled June 6 predictions were read. June 6 and later outcomes and the sealed evaluation split remain untouched. The pinned dataset revision is `01a4be637d72261d180f14a96c3c1aec8c0c1e1e`.

## Explanation architecture and publication

The package provides exact Ridge contribution calculation, neural Integrated Gradients, global feature/temporal summaries, historical reconstruction evidence, calibrated forecast uncertainty, inventory arithmetic, planner counterfactuals and a typed JSON-compatible explanation request/response interface. Computation is independent of application frameworks. Forecast provenance and configuration are verified by checksums. The existing optimizer and model preprocessing are reused. The 100-series sample passed validation before full publication; a representative subset of 500 series includes the frozen sample plus 400 deterministically allocated historical-volume/exposure series.

| Published evidence | Count |
| --- | ---: |
| June 6 model-series summaries | 100,000 |
| Ridge A summaries | 50,000 |
| DL-B summaries | 50,000 |
| Detailed Ridge local records | 50,000 |
| Ridge feature contributions | 900,000 |
| DL-B primary detailed attributions | 500 |
| DL-B historical-day contributions | 14,000 |
| DL-B alternate-reference detailed attributions | 100 |
| Frozen sample historical selling hours reconciled | 1,600 |
| Planner scenario comparisons | 1,600 |

Detailed neural attributions are available on demand for every frozen series through the verified compact sequence cache and saved local weights. The 50,000 DL-B summaries contain forecast, uncertainty and inventory provenance regardless of whether a detailed attribution is cached.

## Exact Ridge explanations

The actual fitted median imputer and standardizer transform the frozen 18 Group A features in their deployed float32 input path. The reference vector is zero in standardized space, representing the fitted preprocessing mean, and the reference prediction is the fitted intercept 0.9167488284. Contributions use the fitted coefficient times each standardized value. All raw predictions reconstruct from intercept plus feature effects. Nonnegative prediction clipping is a separate positive adjustment. There were 56 clipped final forecasts. The maximum full-population additivity residual was 7.10543e−15 normalized units and the maximum difference against the saved forecast was 0.0. Matching outer-fold explanations on 10,500 representative development targets also reconciled to 7.10543e−15 maximum residual.

| Global feature | Mean absolute effect | Mean signed effect | Final standardized coefficient |
| --- | ---: | ---: | ---: |
| Sales mean 7 days | 0.306321 | 0.070663 | 0.576928 |
| Sales lag 1 day | 0.134038 | 0.023631 | 0.248111 |
| Weekend | 0.073975 | −0.001085 | 0.088234 |
| Sales lag 7 days | 0.059641 | 0.014251 | 0.147960 |
| Sales lag 14 days | 0.057825 | 0.015392 | 0.098208 |
| Sales mean 28 days | 0.040571 | 0.009710 | 0.050937 |

The global effects use the appropriate frozen outer-fold models and their matching predictions; the coefficients in the last column describe the June 6 final model. The mean sum of absolute feature effects per target is 0.385895 for rolling statistics, 0.134038 for recent sales, 0.117593 for calendar, 0.087691 for missing-history indicators, 0.059641 for weekly seasonality and 0.057825 for longer-history lags. These groups are correlated. The recorded global table includes signed direction distributions, historical demand-volume/exposure cohorts and fold summaries. No permutation-based independent causal attribution is claimed.

## DL-B Integrated Gradients fidelity and temporal behavior

The actual frozen LSTM is evaluated through its deployed inverse-log1p and nonnegative clipping transform. The primary reference replaces historical demand with zero while holding original availability masks and target calendar fixed. Starting at 32 midpoint integration steps, the procedure adaptively doubles resolution up to 512 when the predefined tolerance is exceeded (0.002 absolute plus 0.5% of actual-minus-reference magnitude). Each computational batch contains at most 16 series. The final full-population point prediction parity against saved values was 0.0; detailed attribution forward parity maximum difference was 2.38419e−7, below the configured prediction tolerance.

| Fidelity diagnostic | Measured result |
| --- | ---: |
| Primary detailed cases | 500 |
| Primary completeness failures | 0 |
| Initial mean absolute residual | 0.00481618 |
| Final mean absolute residual | 0.00191729 |
| Final 95th percentile absolute residual | 0.00594680 |
| Final maximum absolute residual | 0.03425217 |
| Maximum residual / allowed tolerance | 0.9851 |
| Cases at 64 steps | 372 |
| Cases at 128 steps | 128 |
| Alternative reference failures | 0 of 100 |
| Alternate maximum absolute residual | 0.00064884 |
| Rank correlation between reference choices (matched 100 cases) | 0.976464 |

The maximum absolute residual is retained explicitly; it is within the scale-aware tolerance. The alternate reference replaces available demand with its own eligible sequence mean and leaves missing positions unavailable. The rank correlation shows similar temporal ordering across these two references, while values remain baseline dependent. A separate synthetic short-history diagnostic masks the oldest 14 days for 16 representative cases, yielding mean absolute forecast change 0.049303 and zero completeness failures. This sensitivity is a computational perturbation, not observed missingness or a feasible retail intervention.

| Recent days | Mean absolute IG window sum | Mean absolute window ablation | Mean absolute discrepancy |
| --- | ---: | ---: | ---: |
| 1 | 0.160999 | 0.275149 | 0.117745 |
| 7 | 0.609530 | 0.674834 | 0.081250 |
| 14 | 0.770349 | 0.808923 | 0.041466 |
| 28 | 0.843722 | 0.843862 | 0.001917 |

The largest mean absolute single-day contribution is yesterday (0.160999), followed by lag two (0.125032), lag three (0.086470) and lag four (0.078181). In this representative population the most recent history has the highest attribution magnitude. Nonlinear interactions explain why a window's gradient allocation differs from its direct ablation, particularly for one day. Calendar and availability masks remain fixed, so these are conditional demand effects and their structural channels have zero attribution.

The frozen 100-series primary gradient run took 0.480665 seconds including its ablations (approximately 208 series/s). The additional 400 cases took 1.380153 seconds (approximately 290 series/s), and alternative-reference diagnostics took 0.131722 seconds for 100 cases. Measured throughput varies by integration resolution and hardware. No full-population neural graph is retained.

## Hidden-demand provenance and uncertainty

The May 29 frozen sample consists of 1,600 hourly observations, including 261 flagged hours, four positive-sales flagged hours, four insufficient-support fallback hours and 10.460000 estimated lost normalized units. The hourly selling totals reconcile to their daily counterparts, and every unflagged hour retains its recorded fulfilled sales. For flagged hours, the historical median reconstruction preserves the observed-sales lower bound. Historical support, fallback, method, empirical lower/upper scenarios, dispersion and cutoff come from the verified Phase 9 artifact. An unconstrained hourly median before the observed-sales floor was not persisted, so that field is explicitly null. The June 5 daily calibration source provides fulfilled and reconstructed quantities, stockout hours and scenario bounds; hourly support and fallback details for that daily calibration record are unavailable and remain null.

All 100,000 forecast uncertainty summaries reconcile exactly to the Phase 11 calibration table and published interval quantities. The two primary uncertainty views are A observed-sales and DL-B fully unflagged proxy. Independent development 90% interval coverage is 91.2226% for A (700,000 targets) and 90.7649% for DL-B proxy (424,812 targets). The calibration period is May 30–June 5. Cohort support, fallback, residual radius, interval width and model/calibration versions are included. The minimum encountered support in the final published forecasts is 2,935 for A and 856 for DL-B. Nominal coverage does not assign an individual future outcome a guaranteed probability. True latent demand during actual stockouts is unobserved.

## Inventory explanations and planner scenario sensitivity

Full-population order arithmetic, calibrated interval endpoints, expected shortage, surplus, probability and total scenario cost were reconciled against the published output and existing optimization functions. Maximum order, cost and interval discrepancies are **0.0**. The summary includes target inventory, usable and incoming stock, inventory position, marginal costs, critical fractile, signed unconstrained order, nonnegative adjustment and constraint adjustment. Direct optimizer calls verify the reference recommendation for both models on the 100-series sample. The 1,600 cached counterfactuals use the same residual scenarios and the same optimizer across 200 model-series keys and eight modifications. All these particular scenarios were feasible. The interface also explicitly explains infeasible and zero-order cases.

| Change, frozen sample | A mean order change | DL-B mean order change | A shortage probability change | DL-B shortage probability change |
| --- | ---: | ---: | ---: | ---: |
| Eligible incoming +0.5 | −0.277518 | −0.270576 | −0.099802 | −0.098812 |
| Shortage penalty to 5 | +0.125496 | +0.115459 | −0.080396 | −0.076535 |
| Capacity to 0.75 | −0.438065 | −0.476583 | +0.214455 | +0.232079 |

Incoming quantities can reduce orders and also increase surplus when the position exceeds the target. Average incoming-supply scenario cost increased by 0.132374 for A and 0.138580 for DL-B, because excess starting supply can increase overage cost. This is a simulated cost, not a business result. Higher shortage penalty increases the critical fractile and typically increases preferred stock, while restrictive capacity can raise estimated shortage probability. Lot and minimum constraints may change monotonic behavior via discrete feasible sets. The full scenario JSON includes before/after input and order, expected scenario cost, shortage risk, surplus changes, feasibility and binding reasons.

### Example structured response

For June 6, store 0 and product 4:

| Field | Ridge A | DL-B |
| --- | ---: | ---: |
| Point forecast | 2.382887 | 1.870044 |
| Reference prediction | 0.916749 | 0.123380 |
| 90% lower bound | 0.037166 | 0.000000 |
| 90% upper bound | 4.728608 | 3.803297 |
| Calibration support | 21,376 | 12,098 |
| Target inventory | 2.900455 | 2.098580 |
| Eligible stock position | 0.500000 | 0.500000 |
| Recommended order | 2.400455 | 1.598580 |
| Expected shortage probability | 24.7525% | 24.7525% |
| Expected simulated cost | 1.598301 | 1.270242 |

The exact A local explanation identifies the seven-day rolling mean as a positive 1.058-unit contribution to the reference. DL-B identifies demand two days prior as a positive 0.304-unit contribution relative to the zero-history reference. Counterfactual confirmed incoming 0.5 reduces each order by 0.5 units for this particular series without changing available inventory. The response contains the individual effects, model/reconstruction/calibration provenance, uncertainty metadata, scenario status, deterministic display text and scientific limitations. No external LLM, web framework, database, authentication or frontend component was added.

## Resource and artifact provenance

The supervised generation finished in 15.172 seconds, with complete process-tree accounting and sampled peak RSS of **1,633,730,560 bytes**, below the frozen 2,500,000,000-byte ceiling. The internal generation elapsed 11.318927 seconds and final instantaneous tree RSS was 872,206,336 bytes. The existing available-RAM preflight was preserved. The attribution and verification jobs used bounded batches and one CPU thread for neural differentiation. No additional packages were installed.

Artifact locations relative to `data/processed/explainability-v1/`:

- `june06/summaries.parquet`, `ridge-contributions.parquet`, `ridge-global.csv`.
- `june06/neural-contributions.parquet`, `neural-fidelity.parquet`, `neural-global.csv`, alternate-reference files and compact sequence/calendar cache.
- `june06/reconstruction-hours.parquet`, `reconstruction-daily.parquet`, `scenarios.json`, representative membership and checksummed manifest.
- `evaluation/diagnostics.json` and its verification manifest.
- `execution-manifest.json` links all source versions, software, cutoffs, baseline, tolerances, resource measurement and artifact manifests. Its SHA-256 is `c5a807c5f3005f233a16f621a7b7ee2dbce06f8d79586ab9e51fa80c04674969`.

The summary SHA-256 is `095eeb3551a24754c874011fc86b53055aea495c80ab9e1da6df27c3377e268e`. The exact Ridge detail checksum is `5777ee4998ba87c9716b5c43596f0d491ac07187ed278ac9c17f0440e3b93519` and neural primary detail checksum is `122a97408b1a55d744b86c65a36e8a8675d443351d8fc027d0b25300e2baf1dc`. Existing forecast and optimization artifacts were preserved.

## Engineering quality

Focused RED tests identified the missing explanation modules before implementation. Five focused tests subsequently passed for exact decomposition, gradient integration, structural mask handling, deterministic replay, reconstruction fidelity, uncertainty and scenario arithmetic. The initial offline regression exposed a test fixture whose artificial 600 MB process ceiling was already below the observed test-process residency after importing PyTorch. The fixture was made deterministic to exercise the intended projection guard. No production memory ceiling or safety behavior was changed. The final offline regression passed 305 tests, with 14 real-data tests excluded (pytest recorded elapsed wall time 16,511.55 seconds). The separate authorized integration test passed in 46.06 seconds. It reproduced the six numerical artifact files byte-for-byte in isolated scratch, verified on-demand neural attribution outside the precomputed sample, checked version/key rejection and direct planner agreement, and exercised injected publication failure cleanup. Its supervisor exited successfully in 50.765 seconds with complete resource accounting and peak process-tree RSS 1,735,524,352 bytes.

The consolidated coverage JSON combines the offline regression and the explicit authorized integration test, with production code unchanged and no coverage exclusions added.

| Coverage gate | Required | Measured | Result |
| --- | ---: | ---: | --- |
| Overall statement | 93% | 95.24% | Pass |
| Overall branch | 80% | 86.58% | Pass |
| Overall combined | 90% | 93.19% | Pass |
| Explainability package combined | 90% | 96.55% | Pass |
| Optimization package combined | 90% | 94.64% | Pass |
| Reconstruction package combined | 90% | 93.88% | Pass |
| Existing supervised ML aggregate | 90% | 90.74% | Pass |
| Deep learning package combined | 90% | 96.63% | Pass |

Ruff lint and formatting (194 files), pip dependency integrity and Git diff checks passed. All eight notebook code cells executed on a fresh kernel with zero error outputs. The final revision remains `acea44f` on `main`, with the Phase 12 package, scripts, configuration, tests, reports, notebook and documentation edits uncommitted. The previously existing worker projection test fixture is the only changed test from an earlier phase. Generated artifacts are Git-ignored. No commit, push, deployment or Phase 13 work was performed.

The [executed explanation notebook](../notebooks/09_explainable_ai.ipynb) reads verified artifacts with global importance, local Ridge and inventory waterfalls, neural temporal effects, empirical calibration, historical reconstruction and scenario sensitivity plots. The [implementation guide](../docs/explainable-ai.md) and [measured explanation report](explainability-report.md) describe the method and limitations.

Recommended commit message: `feat: publish faithful forecast explanations and inventory decision transparency`.
