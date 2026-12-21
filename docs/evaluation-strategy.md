# Evaluation strategy

The experiment asks whether reconstructed history helps a planner tomorrow. Compare methods on the same store, product, local selling date and issue time. All forecast and inventory scores use normalized quantities for [06:00, 22:00). Score reports include target definition, scale, eligibility, sample counts and exclusions.

## Splits and experiment control

1. Pin source revision, code revision or source hash, lock file, eligible series list, calendar rules and seed (initial proposal 42). Select complete series by a reproducible rule and freeze membership. Never sample independent hours into different partitions.
2. Confirm date boundaries and overlap from metadata. Prefer the publisher’s `eval` partition as the untouched final block if it follows `train` for the same decision task. Otherwise reserve the last contiguous dates across all stores and document the reason before examining outcomes.
3. Inside development history use expanding training prefixes and subsequent rolling next-day origins. The current proposed calendar is: train days 1–42 (2024-03-28–2024-05-08), validate days 43–49 (2024-05-09–2024-05-15), train through day 49 and validate days 50–56 (2024-05-16–2024-05-22), then train through day 56 and validate days 57–63 (2024-05-23–2024-05-29). Fit the selected specification through day 63 and reserve days 64–70 (2024-05-30–2024-06-05) as a later disjoint calibration block. Days 71–90 (2024-06-06–2024-06-25) remain untouched by the current Phase 5 execution; their later role must be specified before use. This is a proposed schedule, not a result or an inspection of later outcomes. The publisher evaluation dates 2024-06-26–2024-07-02 remain the reserved final test. Verify warm-up, data availability and label latency before modeling begins. Exact dates are also recorded in `configs/preprocessing.toml`.
4. At every origin use only facts available by close of the preceding date. Fit preprocessors, recovery models, aggregate encodings and thresholds on earlier eligible records. Generate historical recovered labels in forward folds. Retrain supervised forecasts only when their training labels have matured. Roll forward observed history as it becomes available using the same fixed update rule for all models.
5. Choose model, cohort rules, cost grid, hyperparameters and promotion criteria on development dates. Fit the selected specification before the reserved calibration block, then calibrate and freeze for final evaluation. Test labels serve scoring only. Do not tune after examining final results.
6. Track data and artifact hashes, seed, feature list, cutoffs, hardware, threads, memory, wall time and failed runs in a local manifest, later MLflow. Log paired differences by origin and store/category. Use date-block uncertainty estimates where enough blocks exist, otherwise publish the per-origin variation and limited support.

### Phase 7 observed-sales baseline protocol

The frozen Phase 7 comparison uses only `sales_lag_1`, `sales_lag_7`,
`sales_mean_7`, and `sales_mean_28` from the Phase 6 raw-history allowlist.
Persistence uses the exact previous date; seasonal naive uses the exact date
seven days earlier; moving averages use available observations on the prior
7 or 28 calendar dates. Missing days do not become zero. A missing primary
value falls back to the exact previous-day observation, then the latest
eligible observation, and is otherwise unavailable.

The three seven-day folds run from May 9 through May 29, 2024. The candidate
catalog is frozen through May 8. At each origin, predictions are emitted
before target labels are revealed; a revealed observation may enter only the
next origin. The primary metric comparison uses the strict common-target
intersection and pools additive error sums. Sample membership is a
retrospective subset, so its metrics are descriptive only. Full-development
execution is gated by measured resources; absence of a full run must not be
filled with extrapolated results. Detailed formulas, artifacts, tests, and
reproduction commands are in the [statistical-baseline guide](statistical-baselines.md)
and [measured report](../reports/baseline-evaluation-report.md).

The 2024-05-30 onward calibration and publisher evaluation partitions remain
outside the Phase 7 analysis boundary. Full-file hashing verifies provenance
without making those later observations available to scoring. Tests that
open `eval.parquet` or inspect complete 90-day sample outcomes are excluded
while this boundary is in force.

## Four different questions

| Task | Reference outcome | Comparison and interpretation |
| --- | --- | --- |
| Observed sales prediction | Recorded sum of hourly sales in the selling window on complete days, including flagged days | Score a sales-trained model against previous-day, seasonal naive and moving average. Also show stocked and flagged cohorts. This measures fulfillment prediction. |
| Hidden demand reconstruction | Concealed known sales on held-out, fully stocked windows | Draw contiguous early, late and full-window masks with lengths from training stockout patterns. Add a stress case biased toward high prior demand. Freeze mask IDs and seed for all methods. Hide daily totals, proxies and aggregates containing masked values. Score hourly MAE, bias and daily recovered totals. |
| Next-day demand forecasting | Window sales on complete, fully stocked target windows as the demand proxy | Evaluate all variants on identical targets. Report quantile quality, stocked-cohort selection bias and on flagged days the fraction below observed sales (a lower bound). Genuine latent target accuracy is unidentifiable. |
| Inventory decision simulation | Common held-out stocked demand traces plus separately labeled sensitivity scenarios on censored days | Compare policies under identical stock, timely receipts, units, demand draws and costs. Publish sensitivity to costs and reconstruction. Actual disposal or realized profit is unavailable. |

Masks can resemble stockout timing while missing customer substitution, partial-hour depletion and unusual peaks that caused a real shortage. A masked stocked hour only establishes performance under that constructed experiment. Keep real-stockout reconstructions out of the ground-truth column.

## Metrics

For `n` matched observations use actual or named proxy `y`, point prediction `f`, error `e = f − y`, quantile prediction `qτ`, and lower/upper bounds `L,U`. Compute per cohort and overall. Use pooled sums for aggregate ratios and show unweighted per-series summaries separately.

| Metric | Formula | Interpretation and limitation |
| --- | --- | --- |
| MAE | `Σ abs(e) / n` | Typical absolute error in normalized units. Hides direction and weights every row equally. |
| RMSE | `sqrt(Σ e² / n)` | Emphasizes large misses. High-volume spikes can dominate. |
| WAPE | `100 × Σ abs(e) / Σ abs(y)` | Volume-weighted percentage error. Dominated by large series, undefined if denominator is zero. |
| MAPE | `100 × mean(abs(e / y))` over nonzero targets | Percentage error per eligible observation. Small positives can dominate. Report excluded zeros and eligible share. |
| Forecast bias | `Σ e / n` | Positive means overforecast, negative underforecast. Opposing errors can cancel. |
| Pinball loss | `mean(max(τ × u, (τ−1) × u))` with `u = y − qτ` | Measures asymmetric quantile error, compare at identical quantile levels. Its magnitude depends on scale. |
| Prediction interval coverage | `Σ 1[L ≤ y ≤ U] / n` | Compare P10–P90 coverage with nominal 80%. Report mean interval width too, since arbitrarily broad bounds can cover well. |

Keep zero-demand rows for absolute, squared and quantile losses. Return undefined with count and reason for an empty cohort or zero ratio denominator. Do not add an arbitrary epsilon to produce a percentage.

## Matched ablation

| Variant | History and training target | Predictors |
| --- | --- | --- |
| A | Observed sales | Sales lags, summaries and basic calendar |
| B | Reconstructed demand | Identical lag, summary and calendar definitions rebuilt from recovered history |
| C | Same reconstruction as B | B plus as-of context such as historical stockout frequency, weather and known promotion plans |

A→B tests the combined effect of changing historical targets and demand-derived features. B→C tests added context. Hold model family, tuning budget, split dates, forecast keys, cold-start policy and calibration protocol constant. Use the same independent stocked reference for all three. Report coverage lost to any missing predictors separately. Break errors down by volume, weekday, store/category, promotion, history length and prior stockout exposure.

The executed Phase 9 comparison fixes Ridge alpha at 10.0 and uses 1,050,000 matched targets per experiment. It reports fulfilled-sales scoring and the 625,549 fully unflagged-day proxy targets separately. A is the verified Phase 8 champion; B and C reconstruct both historical demand features and the fitted label. The method is selected on May 2–8 synthetic censoring before outer evaluation. The empirical reconstruction ranges are sensitivity scenarios, with formal calibration deferred. See [Phase 9 results](../reports/phase-9-final-report.md).

Phase 10 adds DL-A and DL-B with identical frozen membership, dates, architecture and training policy. Both use full-population fitting and the same chronological matched scoring protocol. DL-A improves observed-sales WAPE relative to A but exceeds the prespecified absolute bias tolerance. DL-B improves the fully unflagged proxy WAPE by 5.7734% relative to B with lower proxy RMSE and absolute bias, and is the provisional demand-aware candidate. The selection is development evidence on a proxy; no reserved calibration or evaluation outcomes were used. See [Phase 10 results](../reports/phase-10-final-report.md).

## Simulated inventory scorecard

For each policy and period let supplied stock `S = usable + timely incoming + order` and scenario demand `D`. Score excess `E = max(S−D,0)`, unmet demand `U = max(D−S,0)` and cost `Co × E + Cu × U`. Report holding/overage and shortage components separately. Cycle service level is the fraction of periods with `U=0`. Fill rate is `1−ΣU/ΣD`, undefined at zero total demand. Distinguish policy targets from realized simulated service.

Compare order-nothing, order-up-to-last-week’s-sales, and a trailing empirical demand quantile with the forecast-based policy. Apply identical positive-part ordering and common starting stock to each. Fix scenario weights and starting conditions before test scoring. Use independent one-period resets, or label any carryover experiment separately. Evaluate costs and fill rate on the realized/common proxy trace, independently of the distribution used to choose the order. Report scenario differences with assumptions attached. Claims about actual waste or financial savings require external operational measurements.

Phase 11 uses the frozen May 9–15 development warm-up for prior-residual initialization and scores May 16–29 independently for five matched point and uncertainty-aware replenishment policies. It compares observed, fully unflagged, reconstructed central, lower and upper reference worlds, with fixed scenario cost and supply sensitivity settings. Calibration outcomes from May 30–June 5 produce final uncertainty thresholds for June 6 only. Development interval evidence is prequential; calibration interval evidence is in-sample. Later outcomes remain sealed. See [Phase 11 results](../reports/phase-11-final-report.md).

Phase 12 evaluates explanation fidelity against existing model predictions and optimization outputs. Ridge decomposition uses the standardized zero reference and includes the clipping adjustment. Neural Integrated Gradients preserve historical availability masks and calendar context; reference sensitivity, window ablation and completeness are separately measured. Repeated artifact generation checks reproducibility without accessing additional outcomes. See [Phase 12 results](../reports/phase-12-final-report.md).
