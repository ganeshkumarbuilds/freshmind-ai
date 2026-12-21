# Resource-efficient neural forecasting

Phase 10 tests two matched global LSTMs. DL-A forecasts observed fulfilled sales from observed history. DL-B forecasts reconstructed demand from causal reconstructed history. Both use the same architecture, masks, calendar inputs and training membership. True latent demand remains unobserved; reconstructed demand is an estimate.

## Sequence and fitting contract

The fixed 28-calendar-day sequence contains a normalized log1p demand value and an availability indicator. Dates before March 28 are padded with zeros and availability zero; observed zero demand retains availability one. The four target-calendar inputs are month, day of month, weekday and weekend. Identifiers only locate series. The first fitted target is March 29. Global scale is the mean log1p of eligible training history and targets with a floor of 0.1. It is fitted independently inside each training prefix. Prediction uses inverse log1p with nonnegative clipping and explicit finite checks.

One unidirectional LSTM layer with hidden size 16 feeds an eight-unit regression head with calendar concatenation. The optimizer is Adam with learning rate 0.001, SmoothL1 loss, gradient norm clipping at 1.0, batch size 512, two fixed epochs, seed 42 and one CPU thread. The inner window is May 2–8 after the May 1 cutoff. No outer loss is used for early stopping or architecture decisions. Contiguous daily arrays and lazy batch indexing avoid materializing overlapping windows. CPU deterministic operations are requested.

The frozen sample precedes a bounded throughput probe. A stratified training policy is selected from initial historical sales volume and stockout exposure, using deterministic proportional allocations. Full-population training is preferred within the measured budget projection. All development validation and final inference use the frozen full population. The three outer cutoffs and final cutoff are unchanged. Fit units are published atomically with model and optimizer state dictionaries, RNG state, source checksums, training membership, architecture and prediction artifacts. Completed compatible units can be reused. A failed incomplete unit is retrained from its deterministic seed.

## Optional framework installation

In the existing Python 3.11 environment, run:

```powershell
.\.venv\Scripts\python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python -m pip check
```

The installed build is `torch 2.7.1+cpu`. Resolved additional dependencies are `filelock 4.6.1`, `fsspec 2026.9.0`, `networkx 3.6.1`, `sympy 1.14.0`, and `mpmath 1.3.0`. Existing workflows do not require Torch. The optional extra is declared in `pyproject.toml`.

Use the existing process-tree supervisor for `scripts/train_deep_learning.py` and `scripts/evaluate_deep_learning.py`, with the 2,500,000,000-byte process-tree ceiling and available-RAM preflight. The local versioned output folder is `data/processed/deep-learning-v1`. `scripts/report_deep_learning.py` reads completed verified artifacts. The sealed evaluation dataset and outcomes after May 29 are outside the pipeline. All May 30 forecasts are unlabeled.

## Adoption criteria

DL-A must improve observed-sales WAPE by at least 1% relative to A with full coverage and acceptable bias and RMSE. DL-B must improve the unflagged demand proxy WAPE by at least 1% relative to B. Bias tolerance is 0.02 normalized units and RMSE tolerance is 1% relative. DL-A additionally permits at most 5% relative WAPE deterioration on the fully unflagged, partially flagged and high prior exposure cohorts where defined. Resource measurements are reviewed before adoption. These are practical engineering thresholds. Previously examined outer development folds are not locked test evidence.
