# Phase 10 — resource-efficient deep learning forecasting

**Completion verdict: COMPLETE.** Both primary neural experiments completed full-population development fitting and final refits, matched evaluation and the frozen adoption decision. The completed quality verification is recorded below.

## Execution and scientific contract

Starting revision `84595c9` on `main`, with a clean working tree. PyTorch CPU `2.7.1+cpu` was installed from the official CPU wheel index in the existing Python 3.11.9 environment. Optional dependencies are documented in [the implementation guide](../docs/deep-learning-forecasting.md). Dependency integrity passed after installation.

DL-A uses observed fulfilled-sales histories and targets. DL-B uses causal reconstructed-demand histories and targets from the verified Phase 9 daily panel. Both use the same lightweight architecture, trainable feature definitions, temporal folds, membership and optimizer settings. The dataset revision is `01a4be637d72261d180f14a96c3c1aec8c0c1e1e`. The 28-day sequences use historical log1p demand with a fold-local global scale and explicit availability mask. March 28 supplies the first historical day and March 29 is the first training target. Known calendar inputs are month, day, weekday and weekend. Target-day outcomes and all outcomes after May 29 are excluded from predictors; May 30 is unlabeled inference. The sealed evaluation split remains untouched.

The fixed CPU LSTM has 1,457 trainable parameters, one 16-unit recurrent layer, an eight-unit regression head and four calendar inputs. Adam uses learning rate 0.001, SmoothL1 loss, gradient clipping at 1.0, batch size 512, two epochs, seed 42 and one CPU thread. Deterministic operations are requested. The inner validation window is May 2–8 after May 1 training. Architecture and epoch policy are fixed before outer scoring.

## Sample and feasibility evidence

Both frozen 100-series sample fits completed on 3,400 targets. DL-A training loss declined from 0.534283 to 0.512028 and inner WAPE from 94.5664% to 93.2579%. DL-B loss declined from 0.525418 to 0.502832 and inner WAPE from 94.3296% to 92.9853%. These small-sample diagnostic results show limited convergence in the short epoch budget. Full fitting uses substantially more optimization steps per epoch.

The bounded training-only throughput probe processed 32,768 examples in 3.2323 seconds, or 10,137.58 examples per second. Projected full training time was 4,064.09 seconds, within the 7,200-second budget. The frozen policy selected all 50,000 series. The memory ceiling and available-RAM preflight remain 2,500,000,000 bytes. Completed compatible fit units are reused after interruption. The incomplete interrupted unit is retrained from its deterministic seed. No model family or architecture search was repeated.

## Measured full-population results

All eight full-population fits completed, and each model has three validation-fold bundles plus a distinct final refit. The prior execution stopped before the second unit published; the resumed execution reused the verified DL-A first fold and both sample units. The resumed supervisor returned exit code zero in 2,320.5 seconds with complete accounting, no kill reason, and a sampled process-tree peak of 612,220,928 bytes. A separate full-population training receipt exists for every unit. Total measured fitting time for the eight completed units was 2,633.062 seconds (43.88 minutes); inference and serialization parity measurement totaled 93.087 seconds. This excludes the interrupted uncompleted fit. Training used all eligible observations with two epochs, and no training subsample replaced the full population.

| Experiment and fold | Distinct fitted targets | Optimization steps | Fit seconds | Prediction and parity seconds | Sampled RSS bytes | Epoch 1 loss | Epoch 2 loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DL-A 1 | 2,050,000 | 8,008 | 392.494 | 26.905 | 470,507,520 | 0.099803 | 0.089817 |
| DL-B 1 | 2,050,000 | 8,008 | 245.653 | 13.825 | 465,514,496 | 0.064769 | 0.055009 |
| DL-A 2 | 2,400,000 | 9,376 | 269.499 | 14.977 | 478,588,928 | 0.096635 | 0.088251 |
| DL-B 2 | 2,400,000 | 9,376 | 313.869 | 10.772 | 490,164,224 | 0.063115 | 0.054824 |
| DL-A 3 | 2,750,000 | 10,744 | 200.076 | 9.335 | 495,149,056 | 0.093222 | 0.085816 |
| DL-B 3 | 2,750,000 | 10,744 | 198.028 | 14.474 | 494,399,488 | 0.061422 | 0.053952 |
| DL-A final | 3,100,000 | 12,110 | 775.271 | 1.249 | 493,068,288 | 0.089599 | 0.082961 |
| DL-B final | 3,100,000 | 12,110 | 238.173 | 1.551 | 470,069,248 | 0.059479 | 0.052680 |

Each fit processed twice its distinct target count, for 41.2 million example presentations across all eight fits. Each serialized state dictionary plus optimizer and random states was 32,384 bytes. Training loss decreased in every fit, with finite gradient checks and clipping enforced. Full-fold predictions were produced using frozen weights, updating historical input sequences for each completed day. All published forecasts passed serialization parity. The 50,000-series final models each refit through May 29, and no May 30 labels were used.

## Matched validation and adoption

The evaluation supervisor completed in 18.047 seconds, with 556,650,496 bytes sampled process-tree peak RSS, complete accounting and exit code zero. Each model was scored on 1,050,000 identical validation targets totaling 1,047,927.656 observed units. The fully unflagged proxy comprises 625,549 targets totaling 599,857.494 observed units. These are previously examined chronological development folds. Pooled errors use additive components and explicit denominator counts.

| Model | All WAPE % | Proxy WAPE % | All MAE | All RMSE | All bias | Coverage % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MA7 | 36.8821 | 35.8939 | 0.368094 | 0.672385 | −0.009352 | 100 |
| A (Phase 8 and 9 observed-sales Ridge) | 35.4420 | 34.0437 | 0.353721 | 0.635451 | 0.011026 | 100 |
| B (Phase 9 reconstructed Ridge) | 37.1048 | 34.1280 | 0.370316 | 0.669361 | 0.084293 | 100 |
| C (Phase 9 contextual Ridge) | 38.8493 | 35.6447 | 0.387726 | 0.684197 | 0.112208 | 100 |
| DL-A | 34.5181 | 33.2396 | 0.344500 | 0.634438 | −0.046640 | 100 |
| DL-B | 35.0607 | 32.1576 | 0.349915 | 0.651407 | 0.033909 | 100 |

DL-A improves fulfilled-sales WAPE by 2.6068% relative to Ridge A (0.9239 percentage points), with comparable RMSE and full coverage. However, its absolute bias of 0.046640 exceeds the frozen tolerance of 0.031026 derived from A's absolute bias plus 0.02. Thus Ridge A remains the observed-sales champion. DL-A remains a verified experimental model.

DL-B improves fully unflagged proxy WAPE by 5.7734% relative to Ridge B (1.9703 percentage points). Its proxy RMSE is 0.511951 compared with B's 0.533594, and absolute proxy bias falls from 0.063130 to 0.009892. Coverage is 100%. Resource use is acceptable and the frozen adoption gates passed. **DL-B becomes the provisional demand-aware candidate**, while Ridge B is preserved. This conclusion concerns the observable proxy and development evidence. True demand during actual stockouts remains unmeasured.

| Validation dates | A all WAPE % | DL-A all WAPE % | B proxy WAPE % | DL-B proxy WAPE % |
| --- | ---: | ---: | ---: | ---: |
| May 9–15 | 38.0839 | 36.2639 | 36.5336 | 33.3378 |
| May 16–22 | 34.5676 | 33.6895 | 33.9409 | 32.3000 |
| May 23–29 | 33.7168 | 33.6296 | 32.1335 | 30.9513 |

Both neural improvements hold in all three respective matched views. DL-A's partial-stockout WAPE is 31.3842% versus A's 31.8662%, and high historical exposure WAPE is 44.7086% versus 45.8640%. Its stronger underforecast bias nevertheless fails adoption. DL-B reduces partial-stockout WAPE from 33.7923% to 32.0633% and high exposure WAPE from 60.0673% to 58.2381% relative to B, although the high-exposure bias remains positive (0.394900). Fully flagged days have small observed-sales volume and very high WAPE; those errors cannot determine latent-demand accuracy. Both neural models produced zero exact-zero predictions out of 1,050,000 validation forecasts, showing positive prediction behavior across the sparse panel. This may be a limitation for genuine zero-demand days. The complete `metrics.csv` contains all requested cohorts, folds, MAPE, coverage, denominators, relative and percentage-point differences. No model was changed after outer scoring.

## Final inference and artifacts

`data/processed/deep-learning-v1/` holds the frozen `policy.json`, two sample units, eight `development-DL-*-fold-*` units and `evaluation/`. Each completed unit includes `weights.pt`, `training_membership.parquet`, `predictions.parquet` and a checksum manifest. Final unit fold 0 for DL-A and DL-B contains the refit through May 29. The evaluation directory holds `metrics.csv`, `may30_predictions.parquet` and references to the verified model artifacts. It contains 2,100,000 matched neural validation records (stored in the separate fold units) and 100,000 combined unlabeled May 30 forecasts. The report renderer and notebook consume these artifacts without training. Existing Phase 7–9 artifacts are preserved.

## Engineering quality

The final offline regression run passed 290 tests, excluding 12 marked real-data tests, in 344.13 seconds. All eight focused neural tests also passed independently. The coverage JSON is `data/processed/deep-learning-v1/coverage-phase10.json`.

| Gate | Required | Measured | Result |
| --- | ---: | ---: | --- |
| Overall statements | 93% | 94.74% | Pass |
| Overall branches | 80% | 86.31% | Pass |
| Overall combined | 90% | 92.68% | Pass |
| Reconstruction package combined | 90% | 93.77% | Pass |
| Existing ML aggregate | 90% | 90.74% | Pass |
| Deep learning package combined | 90% | 96.63% | Pass |

Ruff lint and formatting (160 files), pip dependency integrity and Git diff checks passed. The explicit Phase 10 training-only integration test passed in 5.45 seconds. The fresh-kernel [notebook](../notebooks/07_deep_learning_forecasting.ipynb) executed all seven code cells with zero error outputs. All eleven published fit and evaluation directories passed checksum verification. The May 30 inference artifact SHA-256 is `269579acdfa9e334a4bec9f3b1d3c5d3bdced8b5dcdc44e2a0c766e0b84886c5`; the matched metrics CSV SHA-256 is `cdfda057e5a305acd8927beb7fa1d9f5aec3ed80ec23e0be5391891c0dc91321`. Generated datasets, predictions, checkpoints and coverage output remain ignored by Git. The working tree contains the new optional dependency declaration, neural configuration, package, scripts, tests, notebook, reports and documentation changes on `main` at `84595c9`. No commit or push was performed, and Phase 11 has not started.

Recommended commit message: `feat: complete resource-efficient LSTM forecasting experiments and adoption decision`.
