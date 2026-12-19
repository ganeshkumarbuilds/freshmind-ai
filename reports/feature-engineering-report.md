# Phase 6 feature engineering report

Historical rows require a series known at the origin and a matching development label. March 28 labels are retained separately. Every inference row targets May 9.

## Sample

Published directory `sample-9fbe511c90-e0be6aba4929`. Runtime 7.29 s. Peak process memory 105,066,496 bytes. Free disk at start 16,330,874,880 bytes. Published files occupy 1,304,507 bytes.

Labels 4,200; evaluation metadata 4,200; historical predictors 4,100; unavailable at origin 100; incomplete 28-day history 2,700; inference 100.

| Artifact | SHA-256 |
|---|---|
| eligibility.parquet | `3bb086f63018f571ec974094c1b37ae650a4c68227495a4eb6571b98860dca74` |
| historical.parquet | `9a06baa8e6437ff3eb39d2facb04d8ae7dd3a61059a25f6ffe75940c68c5204e` |
| inference.parquet | `7afaee18f3a7a0f7c2516da4daafea50798f910fdadd31a3b1571f079d29465c` |
| labels.parquet | `11d88f1c92451dde28481e7e86e1532773054fa4cb4c16bf6feb66373b39012b` |
| registry.json | `4ea2701a1a80e7944c25af8bfc73643f922d53b0018e8774ff41b33c5b6a7c63` |

Input daily SHA-256 `4be5909fd95765a8e5530a9665092147b9fd74651dc378a957db7689557b8e5e`. Configuration `9fbe511c9045b270925da189ccd14443dd13e82d0bd9251c72cf603e736e773b`. Implementation `e0be6aba492984c9f20893416cad6e329a824d6970db78ef218f1f34459f8ff8`.

| Table | Logical fingerprint |
|---|---|
| labels | `6c53da5d155805760192b40b65525524cf65f628846996dae885f5d3987017a6` |
| eligibility | `69df35bb78762afeb576146c97a75ba60364badf322f00fa97edaa87049b55de` |
| historical | `2521d12291279a2a4ce843cfd2ca5e626a86784ab2c218f22d267419cbc88007` |
| inference | `523e30d1d6b5ee9d35a82623e958a9306fda8ec7209dab3e3c988a9f3fbad130` |

## Development

Published directory `development-9fbe511c90-e0be6aba4929`. Runtime 63.59 s. Peak process memory 698,220,544 bytes. Free disk at start 16,329,654,272 bytes. Published files occupy 62,824,353 bytes.

Labels 2,100,000; evaluation metadata 2,100,000; historical predictors 2,050,000; unavailable at origin 50,000; incomplete 28-day history 1,350,000; inference 50,000.

| Artifact | SHA-256 |
|---|---|
| eligibility.parquet | `06c8b14272eb55fcaf64b05438e127349555836364d4e5c356130e0aa7c1ebaf` |
| historical.parquet | `be3d781d2112e7a208f7ea7e5af06759e246a68e3c594e605e3157f82f2eb1b9` |
| inference.parquet | `18de3f9f9c39e86ccf2636bfa472050c35da1633812c43364fa643db00e2ca88` |
| labels.parquet | `58b1bd9e07b37811af21a8a5d129bd8bda995aa95e5b8b618c98e66e97667a5d` |
| registry.json | `4ea2701a1a80e7944c25af8bfc73643f922d53b0018e8774ff41b33c5b6a7c63` |

Input daily SHA-256 `e29380b8113d32e4feac95f6f3ed33bca3011e018ea4fb44c471c2134d882b48`. Configuration `9fbe511c9045b270925da189ccd14443dd13e82d0bd9251c72cf603e736e773b`. Implementation `e0be6aba492984c9f20893416cad6e329a824d6970db78ef218f1f34459f8ff8`.

| Table | Logical fingerprint |
|---|---|
| labels | `522344e12c8a19ab8cf4dc72fae6485ddd0be7e7a9028824699befa7ecb2c687` |
| eligibility | `ace3c121393d20a4d887b64c46a10b5cf7bd152e8f1c65ba3e2afd2f22187e4b` |
| historical | `901005dc8dc688f4642fdb4286f84f33d9fb3ed6d7a3ff83d0ae16fbfc6c0d9e` |
| inference | `62a4a55ffa41186e6c7f91fbce503b4f1dde01d0b4084d01c25842fc530aaa03` |

## Development coverage by target date

| Target | Known series with labels | Fewer than 28 days |
|---|---:|---:|
| 2024-03-29 | 50,000 | 50,000 |
| 2024-03-30 | 50,000 | 50,000 |
| 2024-03-31 | 50,000 | 50,000 |
| 2024-04-01 | 50,000 | 50,000 |
| 2024-04-02 | 50,000 | 50,000 |
| 2024-04-03 | 50,000 | 50,000 |
| 2024-04-04 | 50,000 | 50,000 |
| 2024-04-05 | 50,000 | 50,000 |
| 2024-04-06 | 50,000 | 50,000 |
| 2024-04-07 | 50,000 | 50,000 |
| 2024-04-08 | 50,000 | 50,000 |
| 2024-04-09 | 50,000 | 50,000 |
| 2024-04-10 | 50,000 | 50,000 |
| 2024-04-11 | 50,000 | 50,000 |
| 2024-04-12 | 50,000 | 50,000 |
| 2024-04-13 | 50,000 | 50,000 |
| 2024-04-14 | 50,000 | 50,000 |
| 2024-04-15 | 50,000 | 50,000 |
| 2024-04-16 | 50,000 | 50,000 |
| 2024-04-17 | 50,000 | 50,000 |
| 2024-04-18 | 50,000 | 50,000 |
| 2024-04-19 | 50,000 | 50,000 |
| 2024-04-20 | 50,000 | 50,000 |
| 2024-04-21 | 50,000 | 50,000 |
| 2024-04-22 | 50,000 | 50,000 |
| 2024-04-23 | 50,000 | 50,000 |
| 2024-04-24 | 50,000 | 50,000 |
| 2024-04-25 | 50,000 | 0 |
| 2024-04-26 | 50,000 | 0 |
| 2024-04-27 | 50,000 | 0 |
| 2024-04-28 | 50,000 | 0 |
| 2024-04-29 | 50,000 | 0 |
| 2024-04-30 | 50,000 | 0 |
| 2024-05-01 | 50,000 | 0 |
| 2024-05-02 | 50,000 | 0 |
| 2024-05-03 | 50,000 | 0 |
| 2024-05-04 | 50,000 | 0 |
| 2024-05-05 | 50,000 | 0 |
| 2024-05-06 | 50,000 | 0 |
| 2024-05-07 | 50,000 | 0 |
| 2024-05-08 | 50,000 | 0 |

## Predictor profile

Distribution summaries are for the 100-series historical sample. Missing percentages use all development historical predictor rows. Count and indicator columns remain available during warm-up.

| Predictor | Family | Type | Development missing | Sample min | Sample median | Sample max |
|---|---|---|---:|---:|---:|---:|
| sales_lag_1 | A | float64 | 0.00% | 0 | 0.6 | 15.1 |
| sales_lag_1_missing | A | bool | 0.00% | 0 | 0 | 0 |
| sales_lag_7 | A | float64 | 14.63% | 0 | 0.6 | 15.1 |
| sales_lag_7_missing | A | bool | 0.00% | 0 | 0 | 1 |
| sales_lag_14 | A | float64 | 31.71% | 0 | 0.6 | 10.5 |
| sales_lag_14_missing | A | bool | 0.00% | 0 | 0 | 1 |
| sales_mean_7 | A | float64 | 0.00% | 0 | 0.6286 | 7.714 |
| sales_sd_7 | A | float64 | 2.44% | 0 | 0.2718 | 4.828 |
| sales_count_7 | A | int64 | 0.00% | 1 | 7 | 7 |
| sales_missing_days_7 | A | int64 | 0.00% | 0 | 0 | 6 |
| stockout_valid_days_7 | stockout | int64 | 0.00% | 1 | 7 | 7 |
| stockout_missing_days_7 | stockout | int64 | 0.00% | 0 | 0 | 6 |
| stockout_eligible_hours_7 | stockout | int64 | 0.00% | 16 | 112 | 112 |
| stockout_fraction_7 | stockout | float64 | 0.00% | 0 | 0.1875 | 1 |
| unflagged_day_fraction_7 | stockout | float64 | 0.00% | 0 | 0.5714 | 1 |
| sales_mean_28 | A | float64 | 0.00% | 0 | 0.6198 | 5.55 |
| sales_sd_28 | A | float64 | 2.44% | 0 | 0.2872 | 3.729 |
| sales_count_28 | A | int64 | 0.00% | 1 | 21 | 28 |
| sales_missing_days_28 | A | int64 | 0.00% | 0 | 7 | 27 |
| stockout_valid_days_28 | stockout | int64 | 0.00% | 1 | 21 | 28 |
| stockout_missing_days_28 | stockout | int64 | 0.00% | 0 | 7 | 27 |
| stockout_eligible_hours_28 | stockout | int64 | 0.00% | 16 | 336 | 448 |
| stockout_fraction_28 | stockout | float64 | 0.00% | 0 | 0.2031 | 1 |
| unflagged_day_fraction_28 | stockout | float64 | 0.00% | 0 | 0.5 | 1 |
| stockout_hours_lag_1 | stockout | float64 | 0.00% | 0 | 0 | 16 |
| stockout_fraction_lag_1 | stockout | float64 | 0.00% | 0 | 0 | 1 |
| discount_lag_1 | promotion/calendar | float64 | 0.00% | 0.354 | 1 | 1 |
| discount_lag_1_missing | promotion/calendar | bool | 0.00% | 0 | 0 | 0 |
| discount_mean_7 | promotion/calendar | float64 | 0.00% | 0.3571 | 0.9771 | 1 |
| activity_flag_lag_1 | promotion/calendar | float64 | 0.00% | 0 | 0 | 1 |
| activity_flag_lag_1_missing | promotion/calendar | bool | 0.00% | 0 | 0 | 0 |
| activity_flag_mean_7 | promotion/calendar | float64 | 0.00% | 0 | 0 | 1 |
| holiday_flag_lag_1 | promotion/calendar | float64 | 0.00% | 0 | 0 | 1 |
| holiday_flag_lag_1_missing | promotion/calendar | bool | 0.00% | 0 | 0 | 0 |
| holiday_flag_mean_7 | promotion/calendar | float64 | 0.00% | 0 | 0.2857 | 0.7143 |
| precpt_lag_1 | weather | float64 | 0.00% | 0 | 2.373 | 31.29 |
| precpt_lag_1_missing | weather | bool | 0.00% | 0 | 0 | 0 |
| precpt_mean_7 | weather | float64 | 0.00% | 0.0141 | 2.377 | 26.37 |
| avg_temperature_lag_1 | weather | float64 | 0.00% | 14.19 | 19.11 | 27.08 |
| avg_temperature_lag_1_missing | weather | bool | 0.00% | 0 | 0 | 0 |
| avg_temperature_mean_7 | weather | float64 | 0.00% | 14.19 | 18.71 | 26.62 |
| avg_humidity_lag_1 | weather | float64 | 0.00% | 27.95 | 77.06 | 90.16 |
| avg_humidity_lag_1_missing | weather | bool | 0.00% | 0 | 0 | 0 |
| avg_humidity_mean_7 | weather | float64 | 0.00% | 30.52 | 76.94 | 88.68 |
| avg_wind_level_lag_1 | weather | float64 | 0.00% | 1.03 | 1.66 | 3.23 |
| avg_wind_level_lag_1_missing | weather | bool | 0.00% | 0 | 0 | 0 |
| avg_wind_level_mean_7 | weather | float64 | 0.00% | 1.14 | 1.644 | 2.927 |
| store_mean_7 | pooled | float64 | 0.00% | 0 | 0.6571 | 7.714 |
| store_count_7 | pooled | int64 | 0.00% | 1 | 7 | 14 |
| product_mean_7 | pooled | float64 | 0.00% | 0 | 0.6429 | 7.714 |
| product_count_7 | pooled | int64 | 0.00% | 1 | 7 | 35 |
| category_mean_7 | pooled | float64 | 0.00% | 0.1 | 0.8231 | 1.929 |
| category_count_7 | pooled | int64 | 0.00% | 1 | 77 | 175 |
| month | A | int64 | 0.00% | 3 | 4 | 5 |
| day_of_month | A | int64 | 0.00% | 1 | 13 | 31 |
| weekday | A | int64 | 0.00% | 0 | 3 | 6 |
| weekend | A | bool | 0.00% | 0 | 0 | 1 |

## Redundancy and historical example

At least 99% of sample rows share one value (including missing) for sales_lag_1_missing, discount_lag_1_missing, activity_flag_lag_1_missing, holiday_flag_lag_1_missing, precpt_lag_1_missing, avg_temperature_lag_1_missing, avg_humidity_lag_1_missing, avg_wind_level_lag_1_missing.

Largest absolute sample Pearson correlations among nonconstant predictors (pairwise complete rows):

- sales_count_7 and sales_missing_days_7: 1.0000
- sales_count_7 and stockout_missing_days_7: 1.0000
- sales_missing_days_7 and stockout_valid_days_7: 1.0000
- sales_missing_days_7 and stockout_eligible_hours_7: 1.0000
- stockout_valid_days_7 and stockout_missing_days_7: 1.0000

Support counts and exposure denominators can be mechanically related. These descriptive correlations do not measure predictive importance.

One sample series at the final historical target:

```text
store_id                                     897
product_id                                   218
target_date                  2024-05-08 00:00:00
sales_lag_1                                  0.8
sales_mean_7                            0.471429
sales_count_7                                  7
stockout_eligible_hours_7                    112
stockout_fraction_7                     0.044643
category_count_7                              42
```
