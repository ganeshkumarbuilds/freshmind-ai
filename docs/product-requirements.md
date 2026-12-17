# Product requirements

The planned MVP supports a planner deciding how much of one store–product to cover for the next local day. It is a decision-support demo using normalized quantities. Requirements below are acceptance targets for future implementation.

| User | Problem | Workflow |
| --- | --- | --- |
| Supermarket manager | A low-selling item may have been unavailable at peak time. | Select store and date, inspect hourly flags, review tomorrow’s range, record a planning scenario. |
| Grocery store owner | A costly shortage and a costly leftover call for different orders. | Enter usable inventory, timely arrivals and cost weights, vary one assumption, compare quantities. |
| Inventory planner | A point estimate hides service risk. | Review forecast vintage and demand quantiles, choose service or cost policy, inspect risk and export. |
| Retail analyst | Censored targets can make a poor forecast appear accurate. | Compare common folds, stocked cohorts, masked recovery and raw/reconstructed ablations, export denominators. |

## MVP scope

P0 means essential for a valid decision or comparison. P1 completes the user-facing MVP. Each row specifies a testable release condition.

| ID / priority | Capability | Input → output | Acceptance test |
| --- | --- | --- | --- |
| M01 P0 | Historical sales exploration | Store, item, date range → daily series | Totals match a hand-summed fixture. Display scale, gaps and genuine zero sales distinctly. |
| M02 P0 | Stock availability analysis | Hourly flags → timeline and exposure | Show all 24 positions with unknown state visible. Report valid and expected hour counts. |
| M03 P0 | Stockout identification | Business-hour flags → contiguous episodes | In a fixture with two runs separated by a stocked hour, return exactly two episodes and reconcile their length with the daily count. |
| M04 P0 | Hidden demand estimation | Sales, flags, prior history → observed, incremental and reconstructed series | Preserve every stocked value. For a partially censored hour retain recorded sales as a lower bound. Identify method and fallback. |
| M05 P0 | Next-day forecast | Store, product, cutoff → dated median | Return one nonnegative estimate for the next local date and model version, or explicit unavailable status. |
| M06 P0 | Uncertainty | Versioned forecast → bounds and nominal coverage | Publish ordered P10, P50 and P90 with vintage. Display empirical coverage and eligible count for the stated validation cohort. |
| M07 P0 | Inventory recommendation | Demand quantile, usable stock, timely receipts → order | Target 12, usable 5 and receipts 3 yields 4 in matching scenario units. Missing inputs suppress the order. |
| M08 P0 | Inventory risk | Distribution and proposed supply → shortage probability and expected excess | A discrete fixture reproduces hand-calculated probability and expected positive leftover. Label both simulated. |
| M09 P1 | What-if simulation | Saved inputs with one override → paired scenarios | Raising timely arrivals by one lowers a positive unrounded order by one until zero. Preserve the original inputs. |
| M10 P0 | Model comparison | Common forecast keys and folds → metric table | Compare A/B/C on identical targets, show sample size, exclusions and metric denominator, reject unmatched comparisons. |
| M11 P1 | Interactive analytics dashboard | Store/item/date selectors → linked charts and tables | Filter changes update all panels to the same selection, units and vintage. Empty selection yields an explicit state. |
| M12 P1 | Exportable reports | Active selection and scenario → CSV | Export matches displayed rows and carries scale, origin, model version, scenario ID where applicable and simulated labels. |

## Future scope

All rows have P2 priority and require separate delivery decisions.

| ID | Capability | Input → output | Acceptance target |
| --- | --- | --- | --- |
| F01 | Multi-day forecast | Origin and horizon → dated distributions | Return each requested day and score errors by lead time. |
| F02 | Dynamic pricing | Validated elasticity, prices and bounds → price scenario | Enforce price bounds and report the assumed response and uncertainty. |
| F03 | Expiry-aware optimization | Lot quantities and expiries → dated allocation | A test lot expiring before sale contributes zero usable quantity. |
| F04 | Supplier integration | Acknowledged orders and ETAs → inbound ledger | A repeated supplier event produces one receipt entry. |
| F05 | Automated notifications | Risk threshold and user preference → alert | Replaying a qualifying event yields one alert per configured rule. |
| F06 | Multi-store transfers | Stock, transit and constraints → transfer plan | For a two-store fixture conserve quantities and exclude late transfers. |
| F07 | Real-time POS integration | Timestamped sale and correction → updated aggregate | Deduplicate repeated events and reconcile a corrected total with the ledger. |

## Quality and release checks

| ID | Requirement | Proposed acceptance |
| --- | --- | --- |
| N01 | Reliability | Replaying a batch yields one published result per forecast key. Interrupt before publication and the previous complete batch remains readable. |
| N02 | Maintainability | Pure forecasting and inventory modules pass tests without starting a web server or database. |
| N03 | Reproducibility | A fresh run with locked environment, snapshot, folds and seed reproduces keys and metrics within recorded numeric tolerance. |
| N04 | Performance | Target p95 under 2 seconds for 100 sequential warm single-series reads on the reference laptop. Record data size and cache state. |
| N05 | Scalability | Doubling series partitions can be processed sequentially within the same configured memory cap. Record wall time, peak memory and spill size. |
| N06 | Security | A store-scoped user cannot read or export a second store’s records by changing an ID. Validate access on every route. |
| N07 | Explainability | Each order exposes the target quantile, stock, receipts, subtraction, unit and model version. |
| N08 | Data quality | Reject duplicate series dates and malformed hourly arrays, retain reasons, block publication on unresolved stock encoding. |
| N09 | Accessibility | Complete store selection and export by keyboard. Each chart has a labeled table, and stock state is legible without color. |

The default scenario assumes one period, timely replenishment, fixed cost weights and a common normalized scale. Require explicit zero or a supplied value for stock and receipts. Store access, scenario persistence and deployment are planned. Live purchasing, realized waste measurement, causal price optimization and retailer-specific ROI fall outside the MVP. [Decision assumptions](ml-architecture.md) · [Evaluation protocol](evaluation-strategy.md)
