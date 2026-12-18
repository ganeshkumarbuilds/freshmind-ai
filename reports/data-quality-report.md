# FreshRetailNet-50K acquisition and data quality

**WARNING** · Generated 2026-12-18T12:16:22.086749+00:00. Coverage is the full training file unless a section names the evaluation keys or the sample.

Source: Dingdong-Inc, FreshRetailNet-50K v1.0, CC-BY-4.0. Immutable revision `01a4be637d72261d180f14a96c3c1aec8c0c1e1e`. Sales are globally normalized quantities. [Dataset card](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K/blob/main/README.md) · [Wang et al., technical report](https://arxiv.org/abs/2505.16319)

## File integrity and schema

| File | Bytes | Rows | Columns | Local SHA-256 matching publisher |
| --- | ---: | ---: | ---: | --- |
| data/train.parquet | 106,436,287 | 4,500,000 | 19 | `6706832db892bbae4969c19d87e07975d2543d2ba7d7d4756360654785de5a3d` |
| data/eval.parquet | 8,440,124 | 350,000 | 19 | `1b118840664280c6b88bffc84c80ee1f54c05d911e354b7599e5da10995e960e` |

Both footers have the same physical and logical schema. The published field list and both files have 19 fields. The earlier count of 18 was a counting error. The card describes 32-bit elements for hours_stock_status. Both files store INT64 elements. Validation checks the pinned physical width and the binary domain separately.

## Training coverage

4,500,000 records cover 50,000 store–product pairs, 898 stores, 865 products and 18 cities during 2024-03-28 through 2024-06-25. The card lists 865 products and the report lists 863. Use the measured count for this release.

Duplicate keys: 0. Within-series date reversals: 0. Missing internal dates: 0. Missing dates against the full panel: 0. Products mapped to multiple category paths: 0. Category codes with multiple parents at successive levels: [0, 0, 0].

### Fields and missing values

| Field | Arrow type in pinned files | Training rows with null |
| --- | --- | ---: |
| city_id | `int64` | 0 |
| store_id | `int64` | 0 |
| management_group_id | `int64` | 0 |
| first_category_id | `int64` | 0 |
| second_category_id | `int64` | 0 |
| third_category_id | `int64` | 0 |
| product_id | `int64` | 0 |
| dt | `string` | 0 |
| sale_amount | `double` | 0 |
| hours_sale | `list<element: double>` | 0 |
| stock_hour6_22_cnt | `int32` | 0 |
| hours_stock_status | `list<element: int64>` | 0 |
| discount | `double` | 0 |
| holiday_flag | `int32` | 0 |
| activity_flag | `int32` | 0 |
| precpt | `double` | 0 |
| avg_temperature | `double` | 0 |
| avg_humidity | `double` | 0 |
| avg_wind_level | `double` | 0 |

Null elements in length-24 sales/status lists: 0 / 0. Null lists and malformed lengths are counted separately below.

### Row-level checks

Counts are affected rows per rule and can overlap. PASS means no violations. WARNING retains the observation for review. QUARANTINE excludes structurally invalid series from the development sample. ERROR blocks acceptance of a source or chronological split. Raw bytes are preserved.

| Check | Affected training rows | Status |
| --- | ---: | --- |
| invalid_identifier | 0 | PASS |
| invalid_date | 0 | PASS |
| negative_sales | 0 | PASS |
| nonfinite | 0 | PASS |
| sales_length | 0 | PASS |
| status_length | 0 | PASS |
| stock_indicator | 0 | PASS |
| stock_count | 0 | PASS |
| count_mismatch | 0 | PASS |
| sales_mismatch | 0 | PASS |
| binary_flag | 0 | PASS |
| missing_hourly | 0 | PASS |
| discount_range | 34 | WARNING |
| missing_required | 0 | PASS |
| missing_weather | 0 | PASS |

Discount observations below zero: 0. Above one: 34. Keep the source factors and investigate pricing semantics before using them.

## Hourly reconciliation

On 4,500,000 comparable days, 0 published counts disagree with the sum of stockout flags at indices 6 through 21. The publisher masks 1 as stockout, with 0 unflagged. [Publisher reference implementation](https://github.com/Dingdong-Inc/frn-50k-baseline/blob/main/latent_demand_recovery/exp/data/generate_data.py)

| Selling-window status | Training days |
| --- | ---: |
| All 16 hours unflagged | 2,507,994 |
| Partially flagged | 1,810,215 |
| All 16 hours flagged | 181,791 |

Positive sales in flagged hours: 417,269 in the selling window (772,426 across all 24 hours). Zero sales in unflagged hours: 35,831,089 in the selling window (57,893,146 across 24 hours). The within-hour timing of depletion or replenishment is unresolved. Retain these observations.

Daily sales versus all 24 hourly sales: 0 mismatches on 4,500,000 comparable rows. Absolute tolerance 1e-06 plus relative tolerance 1e-06 times absolute daily sales. Maximum absolute difference 7.10543e-15. The separate 16-hour sum across training is 4,277,534.387000 normalized units.

## Evaluation boundary

Read only store_id, product_id and dt from 350,000 evaluation records dated 2024-06-26 through 2024-07-02. Shared pairs: 50,000. Training-only: 0. Evaluation-only: 0. Overlapping business keys: 0. Evaluation duplicates: 0. Missing key IDs: 0. Invalid dates: 0. Missing panel days: 0. Suitable chronological holdout: True.

## Training development sample

Seed 42, 100 complete series, 9,000 rows, 2024-03-28 through 2024-06-25. Exact date sets, all identifiers and hourly list lengths checked on write. Repeated selection and byte checksum verified: True. Zstandard Parquet SHA-256: `a53d9c61bde0522efa302311e1d5acddc4c2a8664fe4a0ceb993a3ff7c92263b`.

## Resource measurements

| Measure | Observed value |
| --- | ---: |
| Configured rows per batch | 10,000 |
| Available RAM before validation | 3,124,781,056 bytes |
| Peak process resident memory | 312,061,952 bytes |
| Free disk before / after validation and sampling | 18,199,998,464 / 18,194,571,264 bytes |
| Integrity and full scans | 31.905 s |
| Total validation and sampling | 51.513 s |
| Immutable input / compressed sample | 114,876,411 / 717,297 bytes |
| Largest staged sample file / disk-backed key index | 717,297 / 0 bytes |

Acquisition stages one file at a time on the destination volume. Its completed temporary training file used 106,436,287 bytes before atomic publication. Runtime measurements vary with hardware, file caches and concurrent work.

## Release decision

Ready for Phase 4 training-data exploration with the documented warnings. Keep evaluation outcomes sealed. Physical inventory, actual lost demand and waste remain unobserved.
