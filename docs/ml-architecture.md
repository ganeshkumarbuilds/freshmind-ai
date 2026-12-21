# Machine learning and inventory decisions

**Prediction contract.** At the close of local day `t`, issue a distribution for one store–product on `t+1` over the 16 selling hours [06:00, 22:00). The modeling target sums normalized quantities over those hours. Display the released 24-hour daily sales field separately in historical exploration. Backtests assume completed day `t` is available by issue time. If ingestion is delayed, roll the last eligible observation back and flag staleness.

## Pipeline and handoffs

| Stage | Method | Artifact or gate |
| --- | --- | --- |
| 1. Acquire and validate | Pin publisher revision, license, hashes, schema and business-hour convention. Inspect metadata and bounded batches before expansion. | Immutable snapshot and validation manifest. Stop on schema or polarity conflict. |
| 2. Explore | On development dates, profile stocked hours, intermittent series, promotions, weekly cycles and hierarchy coverage. | Counts and plots with denominators, missingness and scale. |
| 3. Clean | Preserve raw rows. Enforce unique store–product–date, sort local dates, flag gaps, incomplete arrays, count conflicts and negatives. | Eligible partitions, rejected rows and reason codes. No forward fill of unknown sales. |
| 4. Recover | Compare three methods on pseudo-stockouts. Keep observed, estimated increment, total, method and confidence/support separately. | Causally reconstructed hourly histories and daily targets. |
| 5. Build features | Join on series, target date and cutoff. Rebuild all demand-derived columns for each history variant and origin. | Versioned schema, availability manifest and lag checks. |
| 6. Establish baselines | Score previous-day, weekly naive and moving-average predictions on the same eligible keys. | Baseline report and cold-start coverage. Raw-history work can precede stage 4. |
| 7. Test candidates | Compare pooled linear/tree models with a fixed budget and identical folds. Refit after recovery to test its contribution. | A/B/C comparison, peak memory, runtime and failure log. |
| 8. Quantify uncertainty | Start with an empirical distribution from pretest out-of-fold residuals added to the point forecast. Pool by volume band when supported, otherwise use global residuals. Clip negative draws to zero. Test direct quantile fits as a challenger. | Versioned nonnegative weighted draws or support points, P10/P50/P90, coverage and width. |
| 9. Select inventory | Apply the one-period policy below using the stored distribution and a complete unit-consistent scenario. | Simulated order, risk, cost assumptions and policy version. |
| 10. Explain and monitor | Show policy arithmetic, recent analogues and feature contributions where supported. Use sampled SHAP only if cost permits. Log drift, freshness, stockout share, fallback frequency, interval coverage and errors after labels arrive. | Promoted bundle, run manifest and rollback reference. |

Use pretest calibration dates outside model fitting for interval adjustments. Residuals on fully stocked outcomes estimate uncertainty for that cohort, with possible selection bias on constrained days. Publish coherent ordered quantiles. A model producing only three quantiles can show an interval, but needs a documented distribution model or empirical residual draws before returning tail probabilities or expected costs.

## Reconstructing hidden demand

For each historical day compute estimates with training information available before that day. Keep original sales in unflagged hours. In a flagged hour with observed sales `y`, estimate the full-hour total `m` and store increment `max(0, m - y)`. The estimated total is `y + increment`. Missing sales/status are a separate quality state. Zero sales alone never trigger reconstruction.

| Method | How it estimates a flagged hour | Where it can fail |
| --- | --- | --- |
| Historical in-stock average | Average prior stocked sales for the same store, item and hour. Require a minimum support chosen on development folds. Back off to past category/hour analogues with comparable scale, then mark unavailable if unsupported. | Sparse history and demand surges can make the mean too low. |
| Similar day/hour | Match earlier stocked hours by hour, weekday/weekend and available promotion context. Weight recent matches, log support and fall back to the first method. | Rare campaigns leave few analogues. Matching too many variables increases variance. |
| ML reconstruction | Fit a small pooled regression on earlier stocked hourly sales, calendar, item/store history and eligible context. Predict full-hour demand in flagged positions with a support flag. | Stocked samples may underrepresent demand spikes. A flexible model can amplify selection bias. |

Apply identical synthetic masks to held-out stocked hours, hide all derived totals, score only the concealed values, then test the effect on next-day forecasts. Genuine lost demand is unobservable. Carry multiple recovery methods or low/high increments through inventory sensitivity runs. [Evaluation strategy](evaluation-strategy.md)

## Features available at the issue time

| Feature family | Construction for target day `d = t+1` |
| --- | --- |
| Lags | Join chosen history for `d−1`, `d−7` and `d−14` by exact calendar date. A missing day yields a missing lag and indicator. |
| Rolling averages and standard deviations | Use the previous 7 or 28 calendar days ending at `d−1`, within series. Record valid count and minimum support. |
| Day of week, weekend and holiday | Derive from local target date and a calendar published by the cutoff. Record weekend convention and working-day exceptions if available. |
| Promotion and discount | Use lagged activity/price or a timestamped future plan with issue time at or before cutoff. Omit future values when plan vintage is unavailable. |
| Historical weather | Lag completed daily weather or summarize prior days as of issue time. A future weather forecast would need its issue timestamp. |
| Historical stockout frequency | Divide flagged hours by known eligible business hours in a trailing window ending at `d−1`. Keep the denominator and missing fraction. |
| Product, store and category statistics | Compute expanding or trailing totals/means from eligible earlier dates across members known at cutoff. Freeze hierarchy per origin and use prior-only smoothing for sparse groups. |

Use the same expand/transform code offline and in batch scoring. Fit scaling, encoding, imputation and pooling on each training prefix. Exclude target-day observed aggregates, including totals from other stores. Perturb future rows in a fixture and require earlier features and forecasts to stay identical.

## Model candidates and CPU budget

| Candidate | Role and strength | Limitation | Relative training cost |
| --- | --- | --- | --- |
| Previous day | Fast persistence benchmark | Misses weekly variation | Negligible |
| Seasonal naive | Uses same weekday last week | Sensitive to unusual weeks and missing lag | Negligible |
| Moving average | Smooths intermittent noise | Lags trend and blurs promotions | Low |
| Regularized linear regression | Pooled, interpretable lag and calendar effects | Needs explicit nonlinearities and interactions | Low |
| Random Forest | Captures nonlinear interactions, little scaling needed | Many deep trees consume RAM, poor extrapolation | Moderate to high, cap depth/trees |
| XGBoost | Regularized boosted trees for tabular features | Tuning can dominate CPU time | Moderate to high, bounded histogram fits |
| LightGBM | Histogram-based boosting on larger tables | Small groups can overfit leaf-wise splits | Moderate, cap leaves and threads |
| Quantile regression | Linear or boosted pinball-loss models for asymmetry | Sparse tails and crossing require calibration checks | Low to moderate per quantile |
| Optional LSTM | Tests sequence dependence beyond hand-built lags | Short series, tuning and limited compute can outweigh gains | High. Gate on pretest benefit and measured budget. |

Use lag fallbacks consistently across variants. Record fallback fraction alongside errors. Advance a candidate only if paired validation, calibration and resource use support its intended decision. Deep learning has no assumed advantage.

Phase 9 implements causal hourly reconstruction with a bounded historical ring, daily aggregation, reconstructed-history feature replay and supervised Ridge fits. Versioned artifacts record hashes, cutoffs, support and fallback codes. The verified Phase 8 observed-sales reference and demand-aware candidates remain separately available. See [reconstruction implementation](demand-reconstruction.md).

Phase 10 adds a CPU-only 1,457-parameter LSTM shared across store-product sequences, using a 28-day demand and availability mask with target-calendar features. Fold-local normalization and bounded batches retain all eligible training targets. Both neural experiments completed full-population fitting. DL-A is retained as an experimental challenger; Ridge A remains the observed-sales champion due to the bias gate. DL-B becomes the provisional demand-aware candidate. State dictionaries and checksum manifests preserve all fitted artifacts. See [neural forecasting implementation](deep-learning-forecasting.md).

Phase 11 calibrates the frozen Ridge A and DL-B point models using May 30–June 5 chronological residuals, with cohort and pooled fallback, finite-rank symmetric intervals and empirical signed residual scenarios. A bounded single-period newsvendor engine evaluates feasible continuous or lot-constrained orders and publishes versioned June 6 inference and reference recommendations. See [inventory optimization](inventory-optimization.md).

Phase 12 adds exact standardized Ridge contribution accounting and conditional LSTM Integrated Gradients through the deployed nonnegative inverse-log output. Historical reconstruction evidence, residual-calibration support, cost-optimal inventory target and feasible-order adjustments retain model and artifact provenance. The full-population summary and representative detailed neural cache use distinct counts. See [explainable AI](explainable-ai.md).

## One-period inventory policy

Let `D` be next-day selling-window demand with forecast distribution `F`. Let `Cu > 0` be a marginal understock penalty and `Co > 0` a marginal overstock cost per normalized unit. With linear losses and a single decision before demand, the newsvendor target minimizes expected `Cu × max(D − S, 0) + Co × max(S − D, 0)`. Choose the lowest target stock `S` whose cumulative probability reaches `Cu / (Cu + Co)`. For an explicit cycle service target `p`, use `S = F⁻¹(p)` and record service-policy mode. The achieved fill rate is a separate quantity-weighted measure.

**Recommended order quantity = max(0, target stock − usable inventory − confirmed incoming inventory).**

Usable inventory excludes commitments, expiry and damage. Count receipts only if confirmed and available before the first selling hour. Define safety stock as the chosen target above mean forecast demand when positive. The quantile already includes this buffer. For illustration, a scenario with target 12, usable stock 5 and timely incoming 3 recommends 4 normalized units. Risk uses the final supply including any excess starting stock.

This rule assumes identical units, one period, deterministic timely replenishment, fixed marginal costs, no returns/backlog, no capacity constraints and freely divisible orders. It is advisory. Real deployment needs unit conversion, on-hand accuracy, lead-time variability, pack rounding, minimums, service definition, purchase/salvage costs, remaining shelf life and a review of multi-period carryover. Unknown stock or incoming quantities leave the order unavailable. [Source limitations](data-dictionary.md)
