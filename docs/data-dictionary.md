# FreshRetailNet-50K data dictionary

FreshMind uses Dingdong-Inc’s FreshRetailNet-50K v1.0. Credit Dingdong-Inc and Wang et al. (2025) in distributed reports, retain the license link, and identify transformations such as hourly reconstruction. The publisher lists CC BY 4.0. This dictionary describes published metadata and proposes checks for acquisition. [Official dataset card](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K/blob/main/README.md) · [Technical report](https://arxiv.org/abs/2505.16319) · [License](https://creativecommons.org/licenses/by/4.0/)

**Grain and scale.** Each training row represents one store, product and local date with 24 ordered hourly slots. Daily and hourly sales use a global multiplicative normalization. Preserve that scale in all outputs. Physical packs, kilograms, prices and revenue cannot be recovered from the documented fields alone. The card lists 865 SKUs and the report lists 863. [Publisher’s field definitions](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K/blob/main/README.md) · [Report, section 3](https://arxiv.org/html/2505.16319v1)

**Stock flags.** In the released hourly array, 1 means flagged out of stock and 0 means unflagged. The publisher masks positions equal to 1 and processes indices 6 through 21. Equation 1 of the report defines an availability mask with 1 for available. Name the raw indicator `is_stockout`. Derive `is_available = 1 - is_stockout` only for valid binary observations. Validation compares the summed flags for `[6:22]` with the supplied count. Block recovery if the mapping or reconciliation fails. [Publisher’s preprocessing](https://github.com/Dingdong-Inc/frn-50k-baseline/blob/main/latent_demand_recovery/exp/data/generate_data.py) · [Report, section 4.1](https://arxiv.org/html/2505.16319v1)

## Verified release contract

Phase 3 verified **19 columns** in both immutable Parquet files. The earlier count of 18 was a counting error. Training contains 865 distinct products. The published hourly stock-status type is listed below alongside the measured physical type. All 4,500,000 training rows passed the 16-hour count and 24-hour sales reconciliation checks. Evaluation verification used schema and keys only. [Full quality report](../reports/data-quality-report.md)

## Field contract

Availability is assessed at the close of local day `t` for a forecast of `t+1`. “Catalog” below requires a mapping effective and known by the cutoff. Keep missingness explicit. Quarantine means preserve the offending source row and reason outside the eligible modeling set.

| Field | Published type | Meaning and ML use | Validation and missing values | Availability and leakage control |
| --- | --- | --- | --- | --- |
| city_id | int64 | Store’s city, geographic grouping | Validate integer and store mapping. Unknown group if absent. | Catalog. Apply the historical mapping. |
| store_id | int64 | Store identifier, series key | Require an integer. Quarantine absent keys. | Catalog. Fit store encodings on earlier rows only. |
| management_group_id | int64 | Highest merchandising group, fallback level | Validate hierarchy. Retain unknown group if missing. | Catalog. Freeze hierarchy by origin. |
| first_category_id | int64 | Broad category, pooled history | Check parent membership. Flag absent parent or child. | Catalog. Prevent future reclassification. |
| second_category_id | int64 | Middle category, pooled history | Check against first category. Missing maps to unknown. | Catalog. Compute statistics from prior outcomes only. |
| third_category_id | int64 | Fine category, cold-start fallback | Validate product mapping. Fall back to valid parent. | Catalog. Learn encodings within fold. |
| product_id | int64 | Item identifier, series key | Require integer. Quarantine missing. Check uniqueness with store and date. | Catalog. Treat integer as a label, without ordinal distance. |
| dt | string | Local business date, ordering and calendar features | Parse strictly, reject invalid dates, flag gaps and duplicate keys. | Target date known. A gap is unknown sales. |
| sale_amount | float64 | Normalized daily fulfilled quantity, observed-sales target | Require finite nonnegative values, audit hourly reconciliation with numeric tolerance. Exclude missing labels. | Realized after day closes. Historical lags only. |
| hours_sale | sequence(float64) | Hourly fulfilled quantities, recovery input and masking truth | Require 24 aligned, finite nonnegative entries. Exclude incomplete truth windows. | Historical only. Conceal masked slots and all totals that reveal them. |
| stock_hour6_22_cnt | int32 | Count of flagged business hours, censoring summary | Require 0–16 and equality with valid hourly slice. Flag missing, derive only from a complete slice. | Realized history or scoring cohort. Never a next-day predictor. |
| hours_stock_status | sequence(int32) on card, list(int64) in both files | Hourly availability evidence for recovery | Require 24 binary entries. Missing status remains unknown. Investigate sales during flagged hours. | Realized history or scoring cohort. Future flags excluded from requests. |
| discount | float64 | Price factor, promotional intensity. 0.9 represents 10% off. | Check finiteness, investigate values outside expected 0–1 range. Missing discount stays unknown. | Historical realized factor. Future factor requires a dated plan. |
| holiday_flag | int32 | Holiday indicator, calendar feature | Validate binary coding against a dated local calendar. Mark unresolved dates unknown. | Future value allowed from a calendar published before cutoff. |
| activity_flag | int32 | Promotional activity indicator | Check binary coding and coverage. Missing activity stays unknown. | Future activity requires an archived plan. Otherwise lag or omit. |
| precpt | float64 | Precipitation total, historical weather covariate | Check finite, nonnegative. Flag missing. Verify units before thresholds. | Lag observations. A target-day value requires an archived forecast. |
| avg_temperature | float64 | Mean temperature, weather context | Check finite, audit extremes by city. Flag missing, verify units. | Historical observation only unless a weather forecast was issued by cutoff. |
| avg_humidity | float64 | Mean humidity, weather context | Check finite, verify fractional or percent scale before bounding. Flag missing. | Same as temperature. Avoid same-day realized readings. |
| avg_wind_level | float64 | Mean wind force level, weather context | Check finite and nonnegative, verify level scale. Keep missing indicator. | Lag observations. Avoid target-day observed wind. |

Training dates, null counts, hourly sums and split chronology have been checked for the pinned release. Store time zones, units for weather, release delays, within-hour flag definition and intraday stock changes still require confirmation. Treat release timing as an explicit backtest assumption when timestamps are absent. Reserve the chronological evaluation partition for final scoring.

## Inputs outside the release

| Missing information | Consequence for FreshMind |
| --- | --- |
| Physical stock quantities and unit conversion | A flag cannot supply opening stock or convert normalized output into a purchase order. Require measured inventory and a verified unit mapping for deployment. |
| Purchase costs and shortage penalties | Use user-supplied hypothetical weights for simulations. Currency savings require audited costs. |
| Confirmed supplier orders with arrival times | Require an explicit scenario value for arrivals usable before selling starts. Unknown arrivals stay unknown. |
| Actual discarded quantities and batch expiry dates | Report simulated leftovers. Measuring waste or optimizing by expiry requires lot and disposal records. |
| Actual lost demand | Validate recovery with masked stocked periods and sensitivity analyses. Actual losses during real stockouts remain latent. |
