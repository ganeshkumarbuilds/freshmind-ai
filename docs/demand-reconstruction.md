# Stockout-aware hidden demand reconstruction

Phase 9 reconstructs estimated latent demand from the pinned training prefix through May 29, 2024. Each completed selling day may contribute observed sales and flags to its own reconstruction, using only earlier unflagged hours as historical evidence. Daily predictors for the next day use completed history. May 30 is unlabeled inference. The sealed evaluation split and reserved outcomes remain outside the workflow.

## Methods and selection

- Median uses the same store-product and selling hour in the preceding 28 days, with three valid observations required.
- Hierarchical reconstruction uses the median when supported. Otherwise it scales a product-hour or broader hourly profile by the local series' historical mean. Series without adequate local support retain observed sales.
- Contextual reconstruction uses at least two matching-weekday observations where possible, followed by the hierarchical approach.

Flagged hours use the maximum of observed sales and the estimate. The exact duration of within-hour unavailability is unknown, so adding a full expected hour to positive fulfilled sales would be unjustified. Unflagged sales, including genuine zeros, are preserved. Historical quartiles give empirical lower and upper scenarios, constrained by observed sales. The scaled fallback uses historical dispersion. These estimates do not identify actual unmet demand or calibrated probabilities.

The chronologically held inner window is May 2–8. Synthetic corruption uses seed 42 and deterministic day offsets, preserving original genuine flags separately from artificial masks in memory. Artificially censored values never enter the later historical state. Pooled masked WAPE, MAE and configured method order determine selection. Synthetic masking approximates censorship and cannot validate latent demand during genuine stockouts.

Fallback codes are 0 (unchanged unflagged), 1 (supported local median), 2 (scaled product profile), 3 (scaled broader profile), 4 (insufficient support, observed sales), and 5 (weekday context). Historical support and fallback indicate reliability, with dispersion and lower/upper scenarios describing sensitivity.

## Forecasting protocol

Fixed Ridge alpha 10.0 is used in all experiments. Experiment A reuses verified full-population Phase 8 Group A observed-sales predictions. B rebuilds the same 18 features from reconstructed histories and trains on reconstructed daily targets. C uses all 57 eligible features with reconstructed pooled demand and historical observed stockout/context features. A to B measures the combined target and historical representation change. B to C measures the additional context. Phase 8 Group A+ used observed sales.

Fold cutoffs are May 8, 15 and 22. The final refit cutoff is May 29. Errors use identical frozen keys and pooled additive components. Fully unflagged sales are an imperfect demand proxy. Target-day flags are used only in retrospective scoring. Historical exposure bands are below 10%, 10–50%, and at least 50%. Historical reconstructed daily volume bands are below 0.5, 0.5–2, and at least 2 normalized units. The provisional demand-aware candidate prioritizes complete coverage, then proxy WAPE, absolute bias and experiment identifier. The observed-sales champion remains separately identified. Outer folds are development evidence previously examined.

## Reproducibility

Use the existing `.venv` and 2.5 GB available-RAM preflight and process-tree ceiling. Run the reconstruction script for sample scope before development scope, then the training script against the verified development reconstruction for sample scope followed by development scope. The evaluation script accepts the reconstruction directory and the full development forecast directory. The report script reads the resulting evaluation directory. All paths are local and artifacts have checksum manifests. Expensive operations should run with the existing process-tree supervisor. A compatible completed artifact is reused; a corrupted manifest or incompatible model checkpoint raises an error. Generated data and models remain outside Git.

See [measured reconstruction results](../reports/demand-reconstruction-report.md) and [Phase 9 execution report](../reports/phase-9-final-report.md).
