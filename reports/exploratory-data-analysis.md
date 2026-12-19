# Fulfilled sales and stock availability

FreshRetailNet-50K training, 2024-03-28 through 2024-05-08 inclusive. 2,100,000 store–product days from 50,000 series across 42 dates (all eligible training series). Sales below use globally normalized fulfilled quantities in [06:00,22:00), except the explicitly labeled 24-hour total. Row counts, valid selling hours and contributing entities are the denominators for daily, hourly and group measures respectively.

## Executive summary

The median is 0.600 normalized units and the mean is 0.871 across 2,100,000 store–product days. 6.03% record zero selling-window sales. 206,403 of 7,579,964 flagged hours record positive sales (2.72%). 16,355,477 unflagged hours record zero.

[Ten business questions and their measured answers](business-insights.md)

## Scope and source reconciliation

The immutable Phase 3 training file has 4,500,000 rows, 19 fields and 90 dates (March 28–June 25). The first 42 dates are the longest allowed EDA prefix. Later validation and calibration dates are reserved. The final evaluation file is outside the input allowlist. The Phase 3 manifest supplies these full-training structural references only:

| 90-day training reference | Count |
| --- | --- |
| fully_stocked_days | 2,507,994 |
| partially_stocked_days | 1,810,215 |
| fully_flagged_days | 181,791 |
| positive_flagged_hours | 417,269 |
| zero_unflagged_hours | 35,831,089 |

The seven integer identifiers encode membership. Their means have no business interpretation. The date and ordered hourly arrays supply time. Binary holiday, activity and hourly stockout indicators describe context. Numerical measures include daily and hourly normalized sales, a stockout-hour count, the discount factor and four weather readings.

| level | Distinct IDs in prefix |
| --- | --- |
| city_id | 18 |
| first_category_id | 32 |
| management_group_id | 7 |
| product_id | 865 |
| second_category_id | 84 |
| store_id | 898 |
| third_category_id | 233 |

## Distribution of observed quantities

The mean allocates the total evenly across observations. The median splits ordered observations in half. The standard deviation (sample denominator n−1) measures spread around the mean. Percentiles locate ordered values, and the IQR spans the middle half. Positive moment skewness indicates a longer upper tail. The zero percentage measures how often a recorded value is exactly zero. An em dash indicates an undefined statistic.

| measure | n | mean | sd | min | max | p05 | p25 | median | p75 | p95 | p99 | iqr | skew | zero_pct | outside_fence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| daily | 2,100,000.000 | 0.914 | 1.119 | 0.000 | 29.900 | 0.000 | 0.400 | 0.600 | 1.100 | 2.700 | 5.300 | 0.700 | 5.628 | 5.528 | 162,036.000 |
| sales | 2,100,000.000 | 0.871 | 1.084 | 0.000 | 29.800 | 0.000 | 0.300 | 0.600 | 1.000 | 2.600 | 5.100 | 0.700 | 5.804 | 6.028 | 163,056.000 |
| flags | 2,100,000.000 | 3.610 | 4.855 | 0.000 | 16.000 | 0.000 | 0.000 | 0.000 | 6.000 | 16.000 | 16.000 | 6.000 | 1.190 | 51.925 | 107,271.000 |
| discount | 2,100,000.000 | 0.919 | 0.122 | 0.000 | 1.088 | 0.688 | 0.863 | 1.000 | 1.000 | 1.000 | 1.000 | 0.137 | -2.570 | 0.351 | 76,053.000 |
| precpt | 2,100,000.000 | 2.919 | 2.984 | 0.000 | 42.500 | 0.743 | 1.555 | 2.326 | 3.307 | 6.201 | 18.185 | 1.752 | 4.715 | 0.316 | 116,185.000 |
| avg_temperature | 2,100,000.000 | 19.349 | 2.569 | 12.060 | 27.330 | 15.820 | 17.460 | 19.080 | 20.660 | 25.520 | 26.640 | 3.200 | 0.892 | 0.000 | 107,566.000 |
| avg_humidity | 2,100,000.000 | 75.343 | 9.988 | 27.350 | 100.000 | 42.820 | 74.340 | 76.990 | 80.210 | 84.160 | 86.360 | 5.870 | -3.000 | 0.000 | 135,787.000 |
| avg_wind_level | 2,100,000.000 | 1.722 | 0.416 | 1.000 | 3.570 | 1.210 | 1.410 | 1.620 | 1.970 | 2.550 | 2.810 | 0.560 | 0.854 | 0.000 | 20,070.000 |
| positive_sales | 1,973,408.000 | 0.926 | 1.095 | 0.060 | 29.800 | 0.200 | 0.400 | 0.600 | 1.100 | 2.700 | 5.200 | 0.700 | 5.874 | 0.000 | 149,035.000 |

Daily refers to all 24 hours. Sales and positive_sales refer to the 16-hour sum, the latter conditional on positive days. Weather statistics here count store–product days. Exact percentiles interpolate within cumulative value frequencies. Outside_fence counts values beyond Q1−1.5×IQR or Q3+1.5×IQR. These observations stay in the data.

## Hours, dates and the week

Mean fulfilled sales per store–product hour peak at 09:00 (0.1005) and reach their minimum at 21:00 (0.0136). Weekend sales average 1.033 per store–product day, versus 0.806 on weekdays. The groups contain 600,000 and 1,500,000 days.

| hour | count | sales | mean | flag | flag_pct | flag_sales | unflagged_sales |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 6 | 2,100,000.000 | 60,705.200 | 0.029 | 158,197.000 | 7.533 | 846.600 | 59,858.600 |
| 7 | 2,100,000.000 | 121,469.300 | 0.058 | 129,852.000 | 6.183 | 329.000 | 121,140.300 |
| 8 | 2,100,000.000 | 185,238.100 | 0.088 | 146,703.000 | 6.986 | 907.900 | 184,330.200 |
| 9 | 2,100,000.000 | 211,021.700 | 0.100 | 183,942.000 | 8.759 | 2,107.600 | 208,914.100 |
| 10 | 2,100,000.000 | 193,101.000 | 0.092 | 238,338.000 | 11.349 | 2,249.400 | 190,851.600 |
| 11 | 2,100,000.000 | 137,836.200 | 0.066 | 305,142.000 | 14.531 | 1,596.900 | 136,239.300 |
| 12 | 2,100,000.000 | 105,166.700 | 0.050 | 363,087.000 | 17.290 | 1,613.200 | 103,553.500 |
| 13 | 2,100,000.000 | 97,503.900 | 0.046 | 403,367.000 | 19.208 | 2,053.800 | 95,450.100 |
| 14 | 2,100,000.000 | 113,448.500 | 0.054 | 434,284.000 | 20.680 | 2,494.200 | 110,954.300 |
| 15 | 2,100,000.000 | 143,307.000 | 0.068 | 481,671.000 | 22.937 | 2,238.600 | 141,068.400 |
| 16 | 2,100,000.000 | 149,515.700 | 0.071 | 574,985.000 | 27.380 | 2,121.500 | 147,394.200 |
| 17 | 2,100,000.000 | 109,547.300 | 0.052 | 692,782.000 | 32.990 | 2,237.100 | 107,310.200 |
| 18 | 2,100,000.000 | 71,727.944 | 0.034 | 784,822.000 | 37.372 | 2,297.830 | 69,430.114 |
| 19 | 2,100,000.000 | 54,665.301 | 0.026 | 845,690.000 | 40.271 | 2,660.995 | 52,004.306 |
| 20 | 2,100,000.000 | 45,433.400 | 0.022 | 895,275.000 | 42.632 | 3,402.600 | 42,030.800 |
| 21 | 2,100,000.000 | 28,591.800 | 0.014 | 941,827.000 | 44.849 | 3,749.600 | 24,842.200 |

| day | n | sales | mean | flag_pct |
| --- | --- | --- | --- | --- |
| Mon | 300,000 | 238,688.910 | 0.796 | 23.225 |
| Tue | 300,000 | 251,303.400 | 0.838 | 23.249 |
| Wed | 300,000 | 246,100.127 | 0.820 | 21.266 |
| Thu | 300,000 | 230,909.906 | 0.770 | 20.834 |
| Fri | 300,000 | 241,515.803 | 0.805 | 20.069 |
| Sat | 300,000 | 312,229.419 | 1.041 | 23.126 |
| Sun | 300,000 | 307,531.480 | 1.025 | 26.146 |

The daily trace uses a trailing seven-date average for descriptive smoothing. It never uses a future day.

## Store, item and merchandising groups

The top 10 of 865 observed products account for 26.36% of normalized window sales. Product 4 contributes 82,362.30 across 32,886 observed days.

Rankings require at least one complete series’ worth of observed days. Each mean divides window sales by its own store–product day count. The full segment table includes 24-hour and window totals, variability, zero and flag rates, contributing store/product counts, and a separately labeled within-sample median with its own support. [Detailed group comparisons](eda-segments.csv)

### Top products

| id | n | stores | products | sales | mean | zero_pct | flag_pct |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4 | 32,886 | 783 | 1 | 82,362.300 | 2.504 | 3.728 | 26.600 |
| 117 | 19,278 | 459 | 1 | 70,431.406 | 3.653 | 3.595 | 22.820 |
| 300 | 17,304 | 412 | 1 | 59,210.779 | 3.422 | 0.520 | 19.925 |
| 70 | 15,582 | 371 | 1 | 52,614.448 | 3.377 | 2.541 | 19.323 |
| 580 | 30,870 | 735 | 1 | 48,455.100 | 1.570 | 0.201 | 26.100 |
| 215 | 25,788 | 614 | 1 | 43,029.730 | 1.669 | 10.990 | 37.863 |
| 267 | 5,502 | 131 | 1 | 42,398.200 | 7.706 | 5.998 | 61.899 |
| 191 | 14,994 | 357 | 1 | 28,343.709 | 1.890 | 8.017 | 27.571 |
| 691 | 8,064 | 192 | 1 | 27,727.200 | 3.438 | 2.716 | 21.796 |
| 118 | 15,498 | 369 | 1 | 27,425.140 | 1.770 | 2.884 | 17.320 |

### Bottom products

| id | n | stores | products | sales | mean | zero_pct | flag_pct |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 384 | 42 | 1 | 1 | 0.000 | 0.000 | 100.000 | 15.327 |
| 827 | 42 | 1 | 1 | 8.200 | 0.195 | 35.714 | 21.726 |
| 383 | 42 | 1 | 1 | 9.000 | 0.214 | 73.810 | 9.226 |
| 840 | 42 | 1 | 1 | 9.400 | 0.224 | 40.476 | 15.030 |
| 696 | 42 | 1 | 1 | 9.800 | 0.233 | 45.238 | 15.774 |
| 173 | 42 | 1 | 1 | 9.870 | 0.235 | 4.762 | 9.970 |
| 197 | 42 | 1 | 1 | 9.900 | 0.236 | 26.190 | 30.060 |
| 89 | 42 | 1 | 1 | 10.000 | 0.238 | 14.286 | 29.464 |
| 8 | 84 | 2 | 1 | 10.800 | 0.129 | 33.333 | 13.839 |
| 178 | 42 | 1 | 1 | 10.850 | 0.258 | 7.143 | 17.857 |

### Top stores

| id | n | stores | products | sales | mean | zero_pct | flag_pct |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 235 | 6,804 | 1 | 162 | 7,354.750 | 1.081 | 2.690 | 21.518 |
| 182 | 6,720 | 1 | 160 | 7,304.560 | 1.087 | 3.482 | 22.639 |
| 263 | 6,762 | 1 | 161 | 7,083.290 | 1.048 | 2.751 | 20.995 |
| 555 | 6,174 | 1 | 147 | 6,842.879 | 1.108 | 2.543 | 20.259 |
| 18 | 6,888 | 1 | 164 | 6,698.640 | 0.973 | 3.920 | 23.249 |
| 145 | 6,216 | 1 | 148 | 6,599.890 | 1.062 | 4.167 | 22.611 |
| 212 | 5,880 | 1 | 140 | 6,080.950 | 1.034 | 3.588 | 21.296 |
| 557 | 5,670 | 1 | 135 | 5,958.980 | 1.051 | 3.774 | 22.366 |
| 554 | 5,334 | 1 | 127 | 5,901.740 | 1.106 | 3.787 | 21.556 |
| 151 | 5,922 | 1 | 141 | 5,837.290 | 0.986 | 2.921 | 21.747 |

## Availability, exposure and possible censoring

7,579,964 of 33,600,000 selling hours are flagged (22.56%). The early eight hours average 11.48% and the late eight 33.64%. 1,076,600 within-day runs average 7.04 hours. 107,271 cover all 16 selling hours.

206,403 of 7,579,964 flagged hours record positive sales (2.72%). 16,355,477 unflagged hours record zero.

| state | n | sales | mean | sd | flag_pct |
| --- | --- | --- | --- | --- | --- |
| full | 107,271 | 3,134.900 | 0.029 | 0.168 | 100.000 |
| partial | 902,300 | 908,913.604 | 1.007 | 1.246 | 40.616 |
| unflagged | 1,090,429 | 916,230.541 | 0.840 | 0.943 | 0.000 |

### Matched comparison in the 100-series sample

Start with 4,200 sampled store–product days over the same dates. Compare each flagged state to unflagged days within a store, product, weekday and activity stratum. Average state-specific sales per day, take their difference, then average strata within pairs and give each supported pair one vote. Counts identify overlap and lost support.

| state | strata | pairs | exposed_days | reference_days | difference |
| --- | --- | --- | --- | --- | --- |
| partial | 640 | 97 | 1,431 | 1,716 | -0.080 |
| full | 100 | 35 | 155 | 272 | -1.017 |

Each difference is flagged-state mean minus unflagged mean, in normalized window sales. Selection into stockouts depends on both customer purchases and supply decisions. This contrast cannot identify a lost-demand quantity.

## Discounts, activity, weather and holidays

Mean window sales are 0.906 on activity days and 0.850 on other days. 24 discount factors exceed one, across 5 stores and 1 products.

| band | n | sales | mean | sd | flag_pct |
| --- | --- | --- | --- | --- | --- |
| 0.8 to <1 | 732,814 | 627,567.695 | 0.856 | 0.872 | 21.045 |
| 1 (reference) | 1,081,657 | 828,773.721 | 0.766 | 0.920 | 22.941 |
| above 1 | 24 | 14.000 | 0.583 | 0.230 | 16.146 |
| below 0.8 | 285,505 | 371,923.629 | 1.303 | 1.804 | 25.000 |

Factor 1 is the reference. Values above 1 remain as observed. Phase 3 reported 34 such observations across all 90 training dates.

| activity_flag | n | mean | sd | flag_pct |
| --- | --- | --- | --- | --- |
| 0 | 1,339,215 | 0.850 | 1.172 | 22.371 |
| 1 | 760,785 | 0.906 | 0.907 | 22.892 |

| holiday_flag | n | mean | sd | flag_pct |
| --- | --- | --- | --- | --- |
| 0 | 1,300,000 | 0.794 | 0.940 | 22.302 |
| 1 | 800,000 | 0.996 | 1.274 | 22.977 |

Holiday comparisons are sensitive to weekday and product mix. The tables below retain their support and category/activity composition.

| weekday | holiday_flag | n | mean | sd | flag_pct |
| --- | --- | --- | --- | --- | --- |
| 0 | 0 | 300,000 | 0.796 | 0.973 | 23.225 |
| 1 | 0 | 300,000 | 0.838 | 1.003 | 23.249 |
| 2 | 0 | 250,000 | 0.779 | 0.929 | 22.201 |
| 2 | 1 | 50,000 | 1.028 | 1.579 | 16.590 |
| 3 | 0 | 200,000 | 0.733 | 0.824 | 21.167 |
| 3 | 1 | 100,000 | 0.842 | 1.080 | 20.169 |
| 4 | 0 | 200,000 | 0.799 | 0.918 | 18.477 |
| 4 | 1 | 100,000 | 0.816 | 1.077 | 23.254 |
| 5 | 1 | 300,000 | 1.041 | 1.279 | 23.126 |
| 6 | 0 | 50,000 | 0.810 | 0.905 | 31.437 |
| 6 | 1 | 250,000 | 1.068 | 1.332 | 25.088 |

| first_category_id | holiday_flag | activity_flag | n | mean | sd | flag_pct |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0 | 0 | 5,331 | 0.368 | 0.202 | 19.518 |
| 0 | 0 | 1 | 4,159 | 0.483 | 0.273 | 24.830 |
| 0 | 1 | 0 | 3,131 | 0.479 | 0.258 | 15.398 |
| 0 | 1 | 1 | 2,709 | 0.641 | 0.346 | 24.511 |
| 1 | 0 | 0 | 89 | 0.310 | 0.271 | 10.674 |
| 1 | 0 | 1 | 67 | 0.557 | 0.434 | 8.675 |
| 1 | 1 | 0 | 45 | 0.256 | 0.255 | 5.833 |
| 1 | 1 | 1 | 51 | 0.390 | 0.291 | 14.828 |
| 2 | 0 | 0 | 31 | 0.752 | 0.452 | 3.427 |
| 2 | 0 | 1 | 73 | 1.023 | 0.536 | 0.942 |
| 2 | 1 | 0 | 11 | 0.855 | 0.423 | 0.000 |
| 2 | 1 | 1 | 53 | 1.085 | 0.687 | 0.000 |
| 3 | 0 | 0 | 879 | 0.313 | 0.295 | 11.625 |
| 3 | 0 | 1 | 1,253 | 0.401 | 0.323 | 18.950 |
| 3 | 1 | 0 | 487 | 0.376 | 0.394 | 9.163 |
| 3 | 1 | 1 | 825 | 0.514 | 0.412 | 20.280 |
| 4 | 0 | 0 | 167,440 | 0.992 | 1.121 | 22.966 |
| 4 | 0 | 1 | 115,648 | 1.039 | 0.972 | 26.160 |
| 4 | 1 | 0 | 101,810 | 1.198 | 1.347 | 22.397 |
| 4 | 1 | 1 | 72,398 | 1.206 | 1.096 | 25.668 |
| 5 | 0 | 0 | 28,768 | 0.445 | 0.535 | 20.512 |
| 5 | 0 | 1 | 14,132 | 0.780 | 0.843 | 15.210 |
| 5 | 1 | 0 | 17,004 | 0.506 | 0.573 | 17.404 |
| 5 | 1 | 1 | 9,396 | 0.971 | 1.227 | 24.663 |
| 6 | 0 | 0 | 653 | 0.153 | 0.205 | 32.954 |
| 6 | 0 | 1 | 907 | 0.311 | 0.243 | 24.621 |
| 6 | 1 | 0 | 365 | 0.213 | 0.215 | 22.226 |
| 6 | 1 | 1 | 595 | 0.383 | 0.289 | 26.607 |
| 7 | 0 | 0 | 21,302 | 0.449 | 0.313 | 15.019 |
| 7 | 0 | 1 | 5,166 | 0.571 | 0.328 | 15.156 |
| 7 | 1 | 0 | 12,490 | 0.579 | 0.405 | 16.542 |
| 7 | 1 | 1 | 3,798 | 0.654 | 0.370 | 19.734 |
| 8 | 0 | 0 | 34,534 | 0.561 | 0.364 | 17.432 |
| 8 | 0 | 1 | 40,476 | 0.703 | 0.504 | 23.185 |
| 8 | 1 | 0 | 21,943 | 0.630 | 0.396 | 16.854 |
| 8 | 1 | 1 | 24,217 | 0.808 | 0.573 | 20.355 |
| 9 | 0 | 0 | 33 | 0.276 | 0.160 | 9.659 |
| 9 | 0 | 1 | 19 | 0.284 | 0.130 | 1.316 |
| 9 | 1 | 0 | 19 | 0.437 | 0.211 | 23.026 |
| 9 | 1 | 1 | 13 | 0.538 | 0.161 | 26.442 |
| 10 | 0 | 0 | 50,855 | 0.663 | 0.714 | 25.094 |
| 10 | 0 | 1 | 22,933 | 0.822 | 0.600 | 21.395 |
| 10 | 1 | 0 | 31,332 | 0.784 | 0.843 | 27.265 |
| 10 | 1 | 1 | 14,076 | 0.917 | 0.703 | 21.364 |
| 11 | 0 | 0 | 11,719 | 0.793 | 0.848 | 14.366 |
| 11 | 0 | 1 | 1,567 | 0.970 | 1.184 | 21.015 |
| 11 | 1 | 0 | 7,241 | 0.854 | 0.931 | 24.152 |
| 11 | 1 | 1 | 935 | 0.911 | 1.161 | 22.346 |
| 12 | 0 | 0 | 675 | 0.581 | 0.264 | 11.565 |
| 12 | 0 | 1 | 261 | 0.696 | 0.276 | 20.881 |
| 12 | 1 | 0 | 489 | 0.731 | 0.470 | 32.132 |
| 12 | 1 | 1 | 87 | 1.233 | 0.359 | 30.172 |
| 13 | 0 | 0 | 272 | 0.266 | 0.180 | 8.938 |
| 13 | 0 | 1 | 326 | 0.747 | 0.296 | 16.507 |
| 13 | 1 | 0 | 170 | 0.294 | 0.178 | 9.632 |
| 13 | 1 | 1 | 198 | 0.691 | 0.340 | 25.410 |
| 14 | 0 | 0 | 4,227 | 0.294 | 0.227 | 24.388 |
| 14 | 0 | 1 | 1,051 | 0.409 | 0.235 | 15.027 |
| 14 | 1 | 0 | 2,763 | 0.319 | 0.254 | 29.524 |
| 14 | 1 | 1 | 485 | 0.540 | 0.304 | 9.987 |
| 15 | 0 | 0 | 11,194 | 0.348 | 0.211 | 18.581 |
| 15 | 0 | 1 | 6,798 | 0.604 | 0.365 | 21.826 |
| 15 | 1 | 0 | 7,447 | 0.429 | 0.263 | 18.392 |
| 15 | 1 | 1 | 3,625 | 0.717 | 0.454 | 24.757 |
| 16 | 0 | 0 | 90,373 | 0.547 | 0.362 | 19.261 |
| 16 | 0 | 1 | 96,229 | 0.709 | 0.485 | 21.420 |
| 16 | 1 | 0 | 56,669 | 0.648 | 0.418 | 19.022 |
| 16 | 1 | 1 | 58,163 | 0.841 | 0.610 | 26.137 |
| 17 | 0 | 0 | 1,439 | 0.217 | 0.214 | 12.009 |
| 17 | 0 | 1 | 433 | 0.415 | 0.446 | 16.166 |
| 17 | 1 | 0 | 895 | 0.263 | 0.249 | 11.501 |
| 17 | 1 | 1 | 257 | 0.492 | 0.463 | 19.577 |
| 18 | 0 | 0 | 38,396 | 0.434 | 0.311 | 16.002 |
| 18 | 0 | 1 | 22,678 | 0.563 | 0.352 | 17.684 |
| 18 | 1 | 0 | 23,841 | 0.484 | 0.339 | 15.906 |
| 18 | 1 | 1 | 13,743 | 0.668 | 0.413 | 19.829 |
| 19 | 0 | 0 | 26 | 0.308 | 0.259 | 37.981 |
| 19 | 0 | 1 | 52 | 0.305 | 0.183 | 16.827 |
| 19 | 1 | 0 | 16 | 0.463 | 0.326 | 15.234 |
| 19 | 1 | 1 | 32 | 0.499 | 0.232 | 18.164 |
| 20 | 0 | 0 | 88,839 | 0.981 | 1.163 | 22.840 |
| 20 | 0 | 1 | 55,019 | 0.957 | 0.842 | 22.060 |
| 20 | 1 | 0 | 53,754 | 1.109 | 1.249 | 21.886 |
| 20 | 1 | 1 | 34,774 | 1.103 | 0.987 | 21.465 |
| 21 | 0 | 0 | 57,548 | 1.328 | 2.451 | 23.354 |
| 21 | 0 | 1 | 16,370 | 0.594 | 0.482 | 19.021 |
| 21 | 1 | 0 | 33,656 | 1.811 | 3.249 | 25.363 |
| 21 | 1 | 1 | 11,832 | 0.698 | 0.529 | 22.243 |
| 22 | 0 | 0 | 2,663 | 0.508 | 0.350 | 6.888 |
| 22 | 0 | 1 | 5,839 | 0.883 | 0.533 | 11.475 |
| 22 | 1 | 0 | 978 | 0.635 | 0.455 | 12.481 |
| 22 | 1 | 1 | 4,254 | 0.956 | 0.548 | 11.685 |
| 23 | 0 | 0 | 3,915 | 0.298 | 0.173 | 12.318 |
| 23 | 0 | 1 | 3,911 | 0.655 | 0.430 | 23.049 |
| 23 | 1 | 0 | 2,691 | 0.339 | 0.201 | 15.062 |
| 23 | 1 | 1 | 2,125 | 0.444 | 0.260 | 40.838 |
| 24 | 0 | 0 | 31,623 | 0.643 | 0.584 | 16.168 |
| 24 | 0 | 1 | 4,335 | 0.793 | 0.644 | 23.958 |
| 24 | 1 | 0 | 19,636 | 0.719 | 0.630 | 17.489 |
| 24 | 1 | 1 | 2,492 | 0.851 | 0.593 | 19.043 |
| 25 | 0 | 0 | 9,901 | 0.790 | 0.883 | 19.895 |
| 25 | 0 | 1 | 811 | 0.788 | 0.510 | 27.489 |
| 25 | 1 | 0 | 5,918 | 0.990 | 1.067 | 18.582 |
| 25 | 1 | 1 | 674 | 0.832 | 0.512 | 24.462 |
| 26 | 0 | 0 | 474 | 0.422 | 0.640 | 11.406 |
| 26 | 0 | 1 | 332 | 0.508 | 0.590 | 12.105 |
| 26 | 1 | 0 | 288 | 0.508 | 0.727 | 16.428 |
| 26 | 1 | 1 | 208 | 0.669 | 0.695 | 16.466 |
| 27 | 0 | 0 | 2,760 | 0.338 | 0.221 | 18.979 |
| 27 | 0 | 1 | 3,220 | 0.440 | 0.217 | 16.623 |
| 27 | 1 | 0 | 1,735 | 0.383 | 0.232 | 15.839 |
| 27 | 1 | 1 | 1,945 | 0.459 | 0.229 | 17.641 |
| 28 | 0 | 0 | 45,554 | 0.759 | 0.790 | 40.238 |
| 28 | 0 | 1 | 6,394 | 0.503 | 0.570 | 10.528 |
| 28 | 1 | 0 | 27,393 | 0.943 | 0.924 | 41.771 |
| 28 | 1 | 1 | 4,575 | 0.516 | 0.569 | 18.568 |
| 29 | 0 | 0 | 70,713 | 0.919 | 0.718 | 29.517 |
| 29 | 0 | 1 | 20,183 | 1.117 | 0.907 | 27.359 |
| 29 | 1 | 0 | 39,925 | 1.577 | 1.829 | 29.252 |
| 29 | 1 | 1 | 16,011 | 2.753 | 2.661 | 30.919 |
| 30 | 0 | 0 | 13,200 | 0.460 | 0.394 | 17.966 |
| 30 | 0 | 1 | 4,220 | 0.433 | 0.290 | 19.329 |
| 30 | 1 | 0 | 8,369 | 0.756 | 0.558 | 21.846 |
| 30 | 1 | 1 | 2,351 | 0.700 | 0.393 | 22.161 |
| 31 | 0 | 0 | 37,928 | 0.573 | 0.450 | 15.876 |
| 31 | 0 | 1 | 11,784 | 0.716 | 0.529 | 21.323 |
| 31 | 1 | 0 | 23,350 | 0.673 | 0.552 | 14.983 |
| 31 | 1 | 1 | 7,242 | 0.861 | 0.636 | 22.298 |

Spearman correlation with mean window sales is 0.177 across 756 city-dates on 42 distinct dates. Weather fields keep their published scales. Each city-date averages recorded weather and summarizes fulfilled sales, their within-city-date standard deviation, and flagged hours across contributing rows. Category-specific rank associations use city-date outcomes for that category and the city-date weather mean.

| category | weather | city_dates | dates | sales_rho | sd_rho | stockout_rho |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | precpt | 378 | 42 | 0.062 | -0.125 | 0.081 |
| 0 | avg_temperature | 378 | 42 | 0.088 | 0.126 | -0.142 |
| 0 | avg_humidity | 378 | 42 | 0.081 | -0.064 | 0.183 |
| 0 | avg_wind_level | 378 | 42 | -0.120 | -0.206 | -0.114 |
| 1 | precpt | 126 | 42 | 0.120 | -0.200 | 0.090 |
| 1 | avg_temperature | 126 | 42 | 0.027 | -0.058 | -0.116 |
| 1 | avg_humidity | 126 | 42 | 0.188 | 0.137 | 0.109 |
| 1 | avg_wind_level | 126 | 42 | -0.062 | 0.012 | 0.042 |
| 2 | precpt | 84 | 42 | -0.123 | 0.525 | 0.161 |
| 2 | avg_temperature | 84 | 42 | -0.100 | -0.014 | -0.021 |
| 2 | avg_humidity | 84 | 42 | -0.062 | 0.110 | 0.123 |
| 2 | avg_wind_level | 84 | 42 | -0.264 | 0.020 | 0.184 |
| 3 | precpt | 420 | 42 | -0.083 | -0.167 | 0.024 |
| 3 | avg_temperature | 420 | 42 | 0.191 | 0.126 | -0.275 |
| 3 | avg_humidity | 420 | 42 | 0.075 | -0.084 | 0.172 |
| 3 | avg_wind_level | 420 | 42 | 0.004 | -0.156 | -0.025 |
| 4 | precpt | 756 | 42 | -0.066 | -0.104 | -0.108 |
| 4 | avg_temperature | 756 | 42 | -0.031 | -0.193 | -0.306 |
| 4 | avg_humidity | 756 | 42 | -0.044 | -0.007 | 0.105 |
| 4 | avg_wind_level | 756 | 42 | 0.154 | 0.179 | 0.121 |
| 5 | precpt | 756 | 42 | 0.007 | -0.164 | -0.061 |
| 5 | avg_temperature | 756 | 42 | 0.358 | 0.171 | -0.144 |
| 5 | avg_humidity | 756 | 42 | -0.226 | -0.345 | 0.022 |
| 5 | avg_wind_level | 756 | 42 | -0.166 | -0.041 | 0.136 |
| 6 | precpt | 378 | 42 | -0.268 | -0.270 | 0.047 |
| 6 | avg_temperature | 378 | 42 | -0.243 | -0.176 | 0.005 |
| 6 | avg_humidity | 378 | 42 | 0.039 | -0.048 | -0.006 |
| 6 | avg_wind_level | 378 | 42 | 0.263 | 0.131 | -0.145 |
| 7 | precpt | 714 | 42 | -0.264 | -0.238 | 0.036 |
| 7 | avg_temperature | 714 | 42 | -0.228 | -0.196 | 0.143 |
| 7 | avg_humidity | 714 | 42 | -0.172 | -0.187 | -0.028 |
| 7 | avg_wind_level | 714 | 42 | 0.074 | 0.027 | -0.107 |
| 8 | precpt | 714 | 42 | 0.039 | 0.020 | 0.059 |
| 8 | avg_temperature | 714 | 42 | -0.088 | -0.202 | -0.022 |
| 8 | avg_humidity | 714 | 42 | 0.154 | 0.195 | 0.188 |
| 8 | avg_wind_level | 714 | 42 | 0.228 | 0.272 | 0.128 |
| 9 | precpt | 84 | 42 | 0.185 | — | -0.139 |
| 9 | avg_temperature | 84 | 42 | 0.116 | — | -0.099 |
| 9 | avg_humidity | 84 | 42 | 0.228 | — | -0.094 |
| 9 | avg_wind_level | 84 | 42 | -0.045 | — | -0.095 |
| 10 | precpt | 714 | 42 | 0.237 | 0.228 | 0.066 |
| 10 | avg_temperature | 714 | 42 | 0.304 | 0.275 | 0.139 |
| 10 | avg_humidity | 714 | 42 | 0.094 | 0.103 | 0.028 |
| 10 | avg_wind_level | 714 | 42 | -0.126 | -0.195 | -0.217 |
| 11 | precpt | 630 | 42 | -0.192 | -0.042 | 0.136 |
| 11 | avg_temperature | 630 | 42 | -0.484 | -0.365 | 0.336 |
| 11 | avg_humidity | 630 | 42 | 0.149 | 0.199 | -0.054 |
| 11 | avg_wind_level | 630 | 42 | 0.097 | 0.138 | 0.063 |
| 12 | precpt | 210 | 42 | 0.168 | -0.097 | 0.052 |
| 12 | avg_temperature | 210 | 42 | 0.055 | -0.008 | 0.363 |
| 12 | avg_humidity | 210 | 42 | 0.165 | 0.047 | -0.031 |
| 12 | avg_wind_level | 210 | 42 | -0.013 | -0.012 | -0.165 |
| 13 | precpt | 42 | 42 | -0.189 | -0.224 | -0.075 |
| 13 | avg_temperature | 42 | 42 | 0.499 | 0.464 | -0.331 |
| 13 | avg_humidity | 42 | 42 | -0.176 | -0.398 | 0.399 |
| 13 | avg_wind_level | 42 | 42 | -0.123 | -0.274 | 0.278 |
| 14 | precpt | 462 | 42 | 0.265 | 0.143 | -0.041 |
| 14 | avg_temperature | 462 | 42 | 0.229 | 0.232 | 0.169 |
| 14 | avg_humidity | 462 | 42 | 0.005 | -0.088 | -0.052 |
| 14 | avg_wind_level | 462 | 42 | -0.075 | -0.211 | -0.027 |
| 15 | precpt | 714 | 42 | 0.291 | 0.150 | 0.054 |
| 15 | avg_temperature | 714 | 42 | 0.305 | 0.161 | 0.004 |
| 15 | avg_humidity | 714 | 42 | 0.159 | 0.138 | 0.030 |
| 15 | avg_wind_level | 714 | 42 | -0.132 | -0.129 | -0.161 |
| 16 | precpt | 756 | 42 | 0.314 | 0.057 | 0.078 |
| 16 | avg_temperature | 756 | 42 | 0.306 | 0.075 | 0.036 |
| 16 | avg_humidity | 756 | 42 | 0.245 | 0.060 | 0.200 |
| 16 | avg_wind_level | 756 | 42 | -0.329 | -0.369 | -0.013 |
| 17 | precpt | 462 | 42 | -0.161 | -0.043 | 0.077 |
| 17 | avg_temperature | 462 | 42 | 0.040 | -0.043 | -0.121 |
| 17 | avg_humidity | 462 | 42 | -0.047 | 0.187 | 0.123 |
| 17 | avg_wind_level | 462 | 42 | -0.190 | -0.004 | 0.102 |
| 18 | precpt | 756 | 42 | -0.061 | -0.306 | 0.059 |
| 18 | avg_temperature | 756 | 42 | -0.106 | -0.349 | 0.115 |
| 18 | avg_humidity | 756 | 42 | 0.018 | -0.199 | 0.041 |
| 18 | avg_wind_level | 756 | 42 | -0.026 | 0.027 | -0.123 |
| 19 | precpt | 84 | 42 | -0.045 | 0.014 | 0.206 |
| 19 | avg_temperature | 84 | 42 | 0.044 | 0.195 | 0.011 |
| 19 | avg_humidity | 84 | 42 | -0.176 | 0.023 | 0.095 |
| 19 | avg_wind_level | 84 | 42 | -0.136 | 0.076 | -0.023 |
| 20 | precpt | 756 | 42 | 0.289 | 0.368 | 0.100 |
| 20 | avg_temperature | 756 | 42 | 0.346 | 0.316 | 0.188 |
| 20 | avg_humidity | 756 | 42 | 0.180 | 0.301 | 0.027 |
| 20 | avg_wind_level | 756 | 42 | -0.202 | -0.063 | -0.131 |
| 21 | precpt | 756 | 42 | 0.308 | 0.322 | 0.016 |
| 21 | avg_temperature | 756 | 42 | 0.395 | 0.345 | -0.158 |
| 21 | avg_humidity | 756 | 42 | 0.217 | 0.277 | 0.121 |
| 21 | avg_wind_level | 756 | 42 | 0.071 | 0.235 | -0.006 |
| 22 | precpt | 504 | 42 | 0.191 | 0.113 | 0.011 |
| 22 | avg_temperature | 504 | 42 | 0.240 | 0.097 | 0.098 |
| 22 | avg_humidity | 504 | 42 | -0.124 | -0.185 | -0.034 |
| 22 | avg_wind_level | 504 | 42 | -0.180 | -0.172 | 0.006 |
| 23 | precpt | 252 | 42 | -0.080 | -0.345 | 0.194 |
| 23 | avg_temperature | 252 | 42 | -0.129 | -0.310 | 0.008 |
| 23 | avg_humidity | 252 | 42 | -0.037 | -0.175 | 0.032 |
| 23 | avg_wind_level | 252 | 42 | -0.179 | -0.340 | -0.021 |
| 24 | precpt | 672 | 42 | 0.308 | 0.199 | 0.021 |
| 24 | avg_temperature | 672 | 42 | 0.454 | 0.330 | 0.027 |
| 24 | avg_humidity | 672 | 42 | 0.020 | 0.002 | 0.095 |
| 24 | avg_wind_level | 672 | 42 | -0.289 | -0.175 | -0.067 |
| 25 | precpt | 714 | 42 | 0.001 | 0.022 | 0.002 |
| 25 | avg_temperature | 714 | 42 | 0.046 | 0.051 | 0.016 |
| 25 | avg_humidity | 714 | 42 | -0.072 | -0.081 | 0.009 |
| 25 | avg_wind_level | 714 | 42 | -0.180 | -0.164 | 0.072 |
| 26 | precpt | 336 | 42 | -0.045 | 0.133 | -0.061 |
| 26 | avg_temperature | 336 | 42 | 0.020 | -0.315 | -0.216 |
| 26 | avg_humidity | 336 | 42 | -0.117 | 0.190 | -0.058 |
| 26 | avg_wind_level | 336 | 42 | -0.143 | 0.017 | 0.024 |
| 27 | precpt | 462 | 42 | -0.225 | -0.159 | -0.112 |
| 27 | avg_temperature | 462 | 42 | 0.198 | -0.265 | -0.065 |
| 27 | avg_humidity | 462 | 42 | -0.375 | -0.038 | -0.015 |
| 27 | avg_wind_level | 462 | 42 | -0.405 | -0.015 | -0.130 |
| 28 | precpt | 756 | 42 | -0.025 | -0.084 | -0.015 |
| 28 | avg_temperature | 756 | 42 | 0.058 | -0.103 | -0.136 |
| 28 | avg_humidity | 756 | 42 | -0.093 | -0.058 | 0.104 |
| 28 | avg_wind_level | 756 | 42 | -0.149 | -0.158 | 0.158 |
| 29 | precpt | 756 | 42 | 0.104 | 0.285 | 0.280 |
| 29 | avg_temperature | 756 | 42 | 0.148 | 0.347 | -0.018 |
| 29 | avg_humidity | 756 | 42 | 0.189 | 0.295 | 0.429 |
| 29 | avg_wind_level | 756 | 42 | 0.059 | 0.013 | 0.103 |
| 30 | precpt | 756 | 42 | 0.175 | 0.070 | 0.141 |
| 30 | avg_temperature | 756 | 42 | 0.132 | -0.034 | -0.081 |
| 30 | avg_humidity | 756 | 42 | 0.263 | 0.195 | 0.221 |
| 30 | avg_wind_level | 756 | 42 | 0.132 | 0.203 | 0.057 |
| 31 | precpt | 714 | 42 | 0.249 | 0.299 | 0.118 |
| 31 | avg_temperature | 714 | 42 | 0.306 | 0.283 | 0.133 |
| 31 | avg_humidity | 714 | 42 | 0.173 | 0.283 | 0.101 |
| 31 | avg_wind_level | 714 | 42 | -0.187 | -0.120 | -0.034 |

## Correlations on city-dates

Each city-date carries equal weight. Pearson measures linear association; Spearman ranks values and measures monotone association. A positive sign means values tend to rise together; a negative sign indicates opposite ordering. Weak coefficients can hide nonlinear relationships. Sales variability partly derives from the same observations as mean sales. City and calendar effects can confound associations. No significance or independence claim is made. Constant columns have undefined correlation.

### Pearson

| variable | precpt | avg_temperature | avg_humidity | avg_wind_level | mean_sales | sales_sd | flag_pct |
| --- | --- | --- | --- | --- | --- | --- | --- |
| precpt | 1.000 | 0.585 | 0.378 | -0.127 | 0.159 | 0.061 | 0.079 |
| avg_temperature | 0.585 | 1.000 | 0.254 | -0.299 | 0.288 | 0.258 | 0.015 |
| avg_humidity | 0.378 | 0.254 | 1.000 | 0.255 | 0.276 | 0.282 | -0.011 |
| avg_wind_level | -0.127 | -0.299 | 0.255 | 1.000 | -0.089 | 0.061 | -0.037 |
| mean_sales | 0.159 | 0.288 | 0.276 | -0.089 | 1.000 | 0.779 | 0.017 |
| sales_sd | 0.061 | 0.258 | 0.282 | 0.061 | 0.779 | 1.000 | -0.092 |
| flag_pct | 0.079 | 0.015 | -0.011 | -0.037 | 0.017 | -0.092 | 1.000 |

### Spearman

| variable | precpt | avg_temperature | avg_humidity | avg_wind_level | mean_sales | sales_sd | flag_pct |
| --- | --- | --- | --- | --- | --- | --- | --- |
| precpt | 1.000 | 0.531 | 0.683 | 0.040 | 0.177 | 0.277 | 0.052 |
| avg_temperature | 0.531 | 1.000 | 0.150 | -0.282 | 0.316 | 0.403 | -0.038 |
| avg_humidity | 0.683 | 0.150 | 1.000 | 0.299 | 0.110 | 0.243 | 0.171 |
| avg_wind_level | 0.040 | -0.282 | 0.299 | 1.000 | -0.098 | 0.073 | -0.030 |
| mean_sales | 0.177 | 0.316 | 0.110 | -0.098 | 1.000 | 0.803 | -0.033 |
| sales_sd | 0.277 | 0.403 | 0.243 | 0.073 | 0.803 | 1.000 | -0.089 |
| flag_pct | 0.052 | -0.038 | 0.171 | -0.030 | -0.033 | -0.089 | 1.000 |

## Intermittent recorded sales in the development sample

Of 100 sampled series, 2 meet the exploratory lumpy criteria on all dates. 12 have insufficient support under the fully stocked restriction (4,200 sample rows before filtering).

ADI equals eligible dates divided by positive dates. Mean gap is elapsed calendar days between successive observed positive dates. CV² squares the sample standard deviation of positive amounts divided by their mean. A missing eligible date breaks a zero run. All-zero histories have undefined ADI and CV²; a single positive provides ADI only. Classifications require 14 eligible dates and two positives. ADI ≥1.32 denotes intermittent spacing and CV² ≥0.49 denotes erratic size. Both together yield lumpy, neither yields smooth. These historical heuristics depend on observation frequency and censoring. [Syntetos, Boylan & Croston (2005)](https://doi.org/10.1057/palgrave.jors.2601841)

| cohort | profile | series | eligible_days | median_zero_pct | median_gap | median_adi | median_cv2 | max_zero_run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all | erratic | 4 | 168 | 1.190 | 1.012 | 1.012 | 0.805 | 1 |
| all | intermittent | 4 | 168 | 39.286 | 1.422 | 1.653 | 0.199 | 18 |
| all | lumpy | 2 | 84 | 44.048 | 1.867 | 1.828 | 0.678 | 7 |
| all | smooth | 90 | 3,780 | 0.000 | 1.000 | 1.000 | 0.183 | 7 |
| stocked | erratic | 4 | 96 | 4.952 | 1.867 | 1.052 | 0.924 | 1 |
| stocked | insufficient | 12 | 101 | 0.000 | 3.556 | 1.000 | 0.145 | 1 |
| stocked | smooth | 84 | 2,030 | 0.000 | 1.667 | 1.000 | 0.174 | 2 |

The five example series are the sample extrema by total window sales, total flagged hours or number of zero days. Tied series use ascending store and product IDs. Amber markers identify a day with at least one flag.

## Figures

![Sales distribution](figures/eda/01_sales_distribution.png)

![Hourly sales pattern](figures/eda/02_hourly_sales_pattern.png)

![Weekday sales](figures/eda/03_weekday_sales.png)

![Daily sales trend](figures/eda/04_daily_sales_trend.png)

![Sales heatmap](figures/eda/05_sales_heatmap.png)

![Product performance](figures/eda/06_product_performance.png)

![Store performance](figures/eda/07_store_performance.png)

![Category comparison](figures/eda/08_category_comparison.png)

![Stockout distribution](figures/eda/09_stockout_distribution.png)

![Hourly stockouts](figures/eda/10_hourly_stockouts.png)

![Stockout duration](figures/eda/11_stockout_duration.png)

![Sales vs stockouts](figures/eda/12_sales_vs_stockouts.png)

![Discount analysis](figures/eda/13_discount_analysis.png)

![Weather relationships](figures/eda/14_weather_relationships.png)

![Holiday comparison](figures/eda/15_holiday_comparison.png)

![Correlation heatmap](figures/eda/16_correlation_heatmap.png)

![Sales concentration](figures/eda/17_sales_concentration.png)

![Intermittent sales](figures/eda/18_intermittent_sales.png)

![Representative series](figures/eda/19_representative_series.png)

## Limitations and hypotheses

Fulfilled sales are a lower bound under the simplified lost-sales assumptions. The data omit physical stock, expiry and true lost demand. The prefix covers only a few weekly cycles. Same-day weather and activity are retrospective context. Future preprocessing should preserve observed zero versus unknown and verify the price-factor exceptions. Later experiments can test whether matched historical hours improve recovery on synthetic masks and whether stocking exposure changes forecast bias. Only the ML evaluation phase can assess those hypotheses on chronological folds.

Deterministic table fingerprint: `d1e2c5b3d886d0e5d5df66cdd4fb0c0d5a17c42a12b44d7b5bec08c5d6722d1a`.
