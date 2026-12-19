# Statistical baseline evaluation

The target is observed normalized fulfilled sales during [06:00, 22:00), not latent demand. Validation labels are used only after each target date's forecasts have been finalized. Analysis is bounded to 2024-05-09 through 2024-05-29; later outcomes remain unopened.

Common-target rows compare all four methods on identical store-product-date keys. WAPE pools absolute errors and actual volume over the 21 daily forecast origins. Positive bias means overforecasting. Sales and absolute errors are in normalized selling-window units.

## Sample

Run `sample-dd7815cc2cfa-42af28941b1b-a53d9c61bde0-7afaee18f3a7-a82aa51aefb4` on 100 frozen series. Published 2,100 target keys and 8,400 prediction rows. Target dates are 2024-05-09 through 2024-05-29.

The sample is a retrospective selection of complete historical series, not a representative sample of genuinely new retail series.

The frozen WAPE → MAE → model-order tie-break selects **ma7** for this descriptive scope (common-target WAPE 36.8467%). It does not establish a universally superior forecasting method.

| model | matched | mae | rmse | wape | mape | bias | coverage_pct | fallback_pct |
|---|---|---|---|---|---|---|---|---|
| ma28 | 2100 | 0.3993 | 0.7877 | 38.0891 | 58.8811 | -0.0330 | 100 | 0 |
| ma7 | 2100 | 0.3862 | 0.7446 | 36.8467 | 58.6321 | -0.0025 | 100 | 0 |
| persistence | 2100 | 0.4623 | 0.8992 | 44.0985 | 69.9079 | 0.0020 | 100 | 0 |
| seasonal_naive | 2100 | 0.4670 | 0.7926 | 44.5464 | 69.1384 | -0.0159 | 100 | 0 |

### Model-specific availability and exclusions

| model | targets | available | matched | missing_labels | excluded | fallback | zero | actual | predicted |
|---|---|---|---|---|---|---|---|---|---|
| ma28 | 2100 | 2100 | 2100 | 0 | 0 | 0 | 69 | 2201.3000 | 2131.9861 |
| ma7 | 2100 | 2100 | 2100 | 0 | 0 | 0 | 69 | 2201.3000 | 2196.0829 |
| persistence | 2100 | 2100 | 2100 | 0 | 0 | 0 | 69 | 2201.3000 | 2205.6000 |
| seasonal_naive | 2100 | 2100 | 2100 | 0 | 0 | 0 | 69 | 2201.3000 | 2167.9000 |

### Excluded target reasons

| group | model | targets | missing_labels | excluded |
|---|---|---|---|---|

### Common Fold

| group | model | matched | mae | wape | bias |
|---|---|---|---|---|---|
| 1 | ma28 | 700 | 0.3925 | 37.2067 | -0.0500 |
| 2 | ma28 | 700 | 0.3878 | 36.6918 | -0.0438 |
| 3 | ma28 | 700 | 0.4175 | 40.4201 | -0.0053 |
| 1 | ma7 | 700 | 0.3857 | 36.5604 | -0.0335 |
| 2 | ma7 | 700 | 0.3689 | 34.9067 | 0.0089 |
| 3 | ma7 | 700 | 0.4041 | 39.1242 | 0.0172 |
| 1 | persistence | 700 | 0.4814 | 45.6374 | -0.0151 |
| 2 | persistence | 700 | 0.4432 | 41.9301 | 0.0049 |
| 3 | persistence | 700 | 0.4622 | 44.7457 | 0.0163 |
| 1 | seasonal_naive | 700 | 0.4526 | 42.9086 | -0.0697 |
| 2 | seasonal_naive | 700 | 0.4684 | 44.3144 | -0.0020 |
| 3 | seasonal_naive | 700 | 0.4798 | 46.4565 | 0.0240 |

### Common Stockout

| group | model | matched | mae | wape | bias |
|---|---|---|---|---|---|
| fully_flagged | ma28 | 65 | 0.6449 | 1133.0116 | 0.6338 |
| partial | ma28 | 801 | 0.4331 | 36.4845 | -0.1252 |
| unflagged | ma28 | 1234 | 0.3644 | 36.0634 | -0.0083 |
| fully_flagged | ma7 | 65 | 0.6812 | 1196.7568 | 0.6680 |
| partial | ma7 | 801 | 0.4143 | 34.9021 | -0.0878 |
| unflagged | ma7 | 1234 | 0.3525 | 34.8874 | 0.0175 |
| fully_flagged | persistence | 65 | 0.5969 | 1048.6486 | 0.5631 |
| partial | persistence | 801 | 0.4973 | 41.8884 | -0.0277 |
| unflagged | persistence | 1234 | 0.4324 | 42.8028 | -0.0082 |
| fully_flagged | seasonal_naive | 65 | 0.6960 | 1222.7027 | 0.6683 |
| partial | seasonal_naive | 801 | 0.4940 | 41.6171 | -0.1050 |
| unflagged | seasonal_naive | 1234 | 0.4373 | 43.2841 | 0.0059 |

### Common Calendar

| group | model | matched | mae | wape | bias |
|---|---|---|---|---|---|
| weekday | ma28 | 1500 | 0.3605 | 37.9539 | 0.0668 |
| weekend | ma28 | 600 | 0.4962 | 38.3371 | -0.2825 |
| weekday | ma7 | 1500 | 0.3575 | 37.6406 | 0.0952 |
| weekend | ma7 | 600 | 0.4581 | 35.3902 | -0.2466 |
| weekday | persistence | 1500 | 0.4467 | 47.0324 | 0.0741 |
| weekend | persistence | 600 | 0.5011 | 38.7159 | -0.1781 |
| weekday | seasonal_naive | 1500 | 0.4238 | 44.6221 | -0.0135 |
| weekend | seasonal_naive | 600 | 0.5748 | 44.4075 | -0.0218 |

### Common Sales

| group | model | matched | mae | wape | bias |
|---|---|---|---|---|---|
| nonzero | ma28 | 2031 | 0.3940 | 36.3546 | -0.0529 |
| zero | ma28 | 69 | 0.5534 | undefined | 0.5534 |
| nonzero | ma7 | 2031 | 0.3815 | 35.2005 | -0.0204 |
| zero | ma7 | 69 | 0.5252 | undefined | 0.5252 |
| nonzero | persistence | 2031 | 0.4632 | 42.7366 | -0.0126 |
| zero | persistence | 69 | 0.4345 | undefined | 0.4345 |
| nonzero | seasonal_naive | 2031 | 0.4638 | 42.7929 | -0.0355 |
| zero | seasonal_naive | 69 | 0.5594 | undefined | 0.5594 |

### Common Volume

| group | model | matched | mae | wape | bias |
|---|---|---|---|---|---|
| high | ma28 | 714 | 0.6636 | 34.3888 | -0.0068 |
| low | ma28 | 735 | 0.2255 | 44.5431 | -0.0587 |
| middle | ma28 | 651 | 0.3055 | 44.0631 | -0.0327 |
| high | ma7 | 714 | 0.6281 | 32.5508 | 0.0237 |
| low | ma7 | 735 | 0.2254 | 44.5217 | -0.0213 |
| middle | ma7 | 651 | 0.3025 | 43.6322 | -0.0099 |
| high | persistence | 714 | 0.7324 | 37.9540 | 0.0098 |
| low | persistence | 735 | 0.2761 | 54.5335 | -0.0022 |
| middle | persistence | 651 | 0.3762 | 54.2514 | -0.0017 |
| high | seasonal_naive | 714 | 0.7280 | 37.7246 | 0.0156 |
| low | seasonal_naive | 735 | 0.2814 | 55.5842 | -0.0362 |
| middle | seasonal_naive | 651 | 0.3902 | 56.2697 | -0.0276 |

### Support

| group | model | matched | mae | wape | bias |
|---|---|---|---|---|---|
| full | ma28 | 2100 | 0.3993 | 38.0891 | -0.0330 |
| full | ma7 | 2100 | 0.3862 | 36.8467 | -0.0025 |
| full | persistence | 2100 | 0.4623 | 44.0985 | 0.0020 |
| full | seasonal_naive | 2100 | 0.4670 | 44.5464 | -0.0159 |

### Volume

| group | model | matched | mae | wape | bias |
|---|---|---|---|---|---|
| high | ma28 | 714 | 0.6636 | 34.3888 | -0.0068 |
| low | ma28 | 735 | 0.2255 | 44.5431 | -0.0587 |
| middle | ma28 | 651 | 0.3055 | 44.0631 | -0.0327 |
| high | ma7 | 714 | 0.6281 | 32.5508 | 0.0237 |
| low | ma7 | 735 | 0.2254 | 44.5217 | -0.0213 |
| middle | ma7 | 651 | 0.3025 | 43.6322 | -0.0099 |
| high | persistence | 714 | 0.7324 | 37.9540 | 0.0098 |
| low | persistence | 735 | 0.2761 | 54.5335 | -0.0022 |
| middle | persistence | 651 | 0.3762 | 54.2514 | -0.0017 |
| high | seasonal_naive | 714 | 0.7280 | 37.7246 | 0.0156 |
| low | seasonal_naive | 735 | 0.2814 | 55.5842 | -0.0362 |
| middle | seasonal_naive | 651 | 0.3902 | 56.2697 | -0.0276 |

### Prior Exposure

| group | model | matched | mae | wape | bias |
|---|---|---|---|---|---|
| flagged | ma28 | 874 | 0.4409 | 40.8637 | -0.0302 |
| unflagged | ma28 | 1226 | 0.3696 | 36.0099 | -0.0350 |
| flagged | ma7 | 874 | 0.4210 | 39.0223 | 0.0105 |
| unflagged | ma7 | 1226 | 0.3615 | 35.2164 | -0.0118 |
| flagged | persistence | 874 | 0.5361 | 49.6882 | 0.0316 |
| unflagged | persistence | 1226 | 0.4096 | 39.9097 | -0.0190 |
| flagged | seasonal_naive | 874 | 0.5041 | 46.7188 | -0.0106 |
| unflagged | seasonal_naive | 1226 | 0.4405 | 42.9184 | -0.0197 |

### Calendar

| group | model | matched | mae | wape | bias |
|---|---|---|---|---|---|
| weekday | ma28 | 1500 | 0.3605 | 37.9539 | 0.0668 |
| weekend | ma28 | 600 | 0.4962 | 38.3371 | -0.2825 |
| weekday | ma7 | 1500 | 0.3575 | 37.6406 | 0.0952 |
| weekend | ma7 | 600 | 0.4581 | 35.3902 | -0.2466 |
| weekday | persistence | 1500 | 0.4467 | 47.0324 | 0.0741 |
| weekend | persistence | 600 | 0.5011 | 38.7159 | -0.1781 |
| weekday | seasonal_naive | 1500 | 0.4238 | 44.6221 | -0.0135 |
| weekend | seasonal_naive | 600 | 0.5748 | 44.4075 | -0.0218 |

### Sales

| group | model | matched | mae | wape | bias |
|---|---|---|---|---|---|
| nonzero | ma28 | 2031 | 0.3940 | 36.3546 | -0.0529 |
| zero | ma28 | 69 | 0.5534 | undefined | 0.5534 |
| nonzero | ma7 | 2031 | 0.3815 | 35.2005 | -0.0204 |
| zero | ma7 | 69 | 0.5252 | undefined | 0.5252 |
| nonzero | persistence | 2031 | 0.4632 | 42.7366 | -0.0126 |
| zero | persistence | 69 | 0.4345 | undefined | 0.4345 |
| nonzero | seasonal_naive | 2031 | 0.4638 | 42.7929 | -0.0355 |
| zero | seasonal_naive | 69 | 0.5594 | undefined | 0.5594 |

### Paired daily MAE differences relative to persistence

Negative differences indicate lower absolute error on the same keys. Dates provide a variability summary; these are not independent series-level confidence intervals.

| model | min | mean | max |
|---|---|---|---|
| ma28 | -0.3863 | -0.0630 | 0.1014 |
| ma7 | -0.3807 | -0.0760 | 0.0686 |
| persistence | 0 | 0 | 0 |
| seasonal_naive | -0.3504 | 0.0047 | 0.2284 |

![sample metrics](figures/baselines/sample-metrics.png)

![sample cohorts](figures/baselines/sample-groups.png)

Runtime 7.35 seconds. Peak process RSS 236,216,320 bytes. Staged payload 785,272 bytes. Analytical input 717,297 bytes; available RAM 4,696,444,928 bytes and free disk 16,215,482,368 bytes at start. Baseline kernel seconds exclude shared feature construction and scoring.

| model | seconds |
|---|---|
| persistence | 0.0452 |
| seasonal_naive | 0.0412 |
| ma7 | 0.0640 |
| ma28 | 0.0572 |

Prevalidation mean-sales tertile thresholds: [0.49523809523809526, 0.8928571428571423]. Full training SHA-256: `6706832db892bbae4969c19d87e07975d2543d2ba7d7d4756360654785de5a3d`. Phase 5 and Phase 6 artifact fingerprints and checksums are recorded in the run manifest.

Run manifest physical SHA-256 and logical row fingerprints:

```json
{
  "physical": {
    "frozen.toml": "dd7815cc2cfaf272142959950866fb7696af1aa621652c5d9780c60ceed20ef4",
    "membership.parquet": "09783936fe6172ca55563a43ceb080c654553f6136e18d5b7bd07179d7e13385",
    "metrics.csv": "81d4e26fb9ae8308d48a941f56bbee9a8bf6d61bd75f26df86f525f3a570bb45",
    "predictions.parquet": "5d2077968e19573d84ee4c25b0a50dc13592f86a405c3fcaedb43eafaa28eb47",
    "scoring.parquet": "a7c3c2f8e44fbdcce78cf71d01605c20cff7a0ad9a8c0e8ec4e20eda965f65f4",
    "targets.parquet": "ec80048d74f655820a448018fce771eb5a2bd28551dcb91f81412283224a877f"
  },
  "logical": {
    "membership": "2e85ec508478ae1a7c4288ec38597ce7e04cf057bbd480ce419712366bdcaad9",
    "predictions": "c48291c2ba639c070144b4f148a16f1d5e6effeb69820b68b0660eefe597bd7d",
    "targets": "31c3e604f9d2644f74bf4a93c592f55ca02ae82df4048f075de3f3e8dcf38160",
    "scoring": "0b901ea5e3ed7fe0558bc33aa394dbfe7b81b63ba8434cfa748207a1bea7fa1a"
  }
}
```

## Development

Run `development-dd7815cc2cfa-42af28941b1b-6706832db892-18de3f9f9c39-fc58cc5ccf2c` on 50,000 frozen series. Published 1,050,000 target keys and 4,200,000 prediction rows. Target dates are 2024-05-09 through 2024-05-29.

The sample is a retrospective selection of complete historical series, not a representative sample of genuinely new retail series.

The frozen WAPE → MAE → model-order tie-break selects **ma7** for this descriptive scope (common-target WAPE 36.8821%). It does not establish a universally superior forecasting method.

| model | matched | mae | rmse | wape | mape | bias | coverage_pct | fallback_pct |
|---|---|---|---|---|---|---|---|---|
| ma28 | 1050000 | 0.3872 | 0.7495 | 38.7961 | 57.7295 | -0.0494 | 100 | 0 |
| ma7 | 1050000 | 0.3681 | 0.6724 | 36.8821 | 56.9166 | -0.0094 | 100 | 0 |
| persistence | 1050000 | 0.4465 | 0.8299 | 44.7349 | 68.9239 | -0.0007 | 100 | 0 |
| seasonal_naive | 1050000 | 0.4410 | 0.7555 | 44.1828 | 67.2064 | -0.0203 | 100 | 0 |

### Model-specific availability and exclusions

| model | targets | available | matched | missing_labels | excluded | fallback | zero | actual | predicted |
|---|---|---|---|---|---|---|---|---|---|
| ma28 | 1050000 | 1050000 | 1050000 | 0 | 0 | 0 | 39942 | 1047927.6560 | 996073.5893 |
| ma7 | 1050000 | 1050000 | 1050000 | 0 | 0 | 0 | 39942 | 1047927.6560 | 1038108.3017 |
| persistence | 1050000 | 1050000 | 1050000 | 0 | 0 | 0 | 39942 | 1047927.6560 | 1047240.5110 |
| seasonal_naive | 1050000 | 1050000 | 1050000 | 0 | 0 | 0 | 39942 | 1047927.6560 | 1026661.5650 |

### Excluded target reasons

| group | model | targets | missing_labels | excluded |
|---|---|---|---|---|

### Common Fold

| group | model | matched | mae | wape | bias |
|---|---|---|---|---|---|
| 1 | ma28 | 350000 | 0.3967 | 40.1878 | -0.0625 |
| 2 | ma28 | 350000 | 0.3845 | 38.2614 | -0.0576 |
| 3 | ma28 | 350000 | 0.3804 | 37.9615 | -0.0281 |
| 1 | ma7 | 350000 | 0.3843 | 38.9356 | -0.0209 |
| 2 | ma7 | 350000 | 0.3630 | 36.1171 | -0.0101 |
| 3 | ma7 | 350000 | 0.3570 | 35.6267 | 0.0030 |
| 1 | persistence | 350000 | 0.4770 | 48.3239 | -0.0009 |
| 2 | persistence | 350000 | 0.4375 | 43.5347 | -0.0029 |
| 3 | persistence | 350000 | 0.4249 | 42.4036 | 0.0019 |
| 1 | seasonal_naive | 350000 | 0.4549 | 46.0848 | -0.0457 |
| 2 | seasonal_naive | 350000 | 0.4446 | 44.2390 | -0.0179 |
| 3 | seasonal_naive | 350000 | 0.4234 | 42.2532 | 0.0028 |

### Common Stockout

| group | model | matched | mae | wape | bias |
|---|---|---|---|---|---|
| fully_flagged | ma28 | 33846 | 0.7389 | 1353.0039 | 0.7300 |
| partial | ma28 | 390605 | 0.4003 | 35.0382 | -0.1429 |
| unflagged | ma28 | 625549 | 0.3600 | 37.5418 | -0.0332 |
| fully_flagged | ma7 | 33846 | 0.7182 | 1315.1053 | 0.7095 |
| partial | ma7 | 390605 | 0.3760 | 32.9158 | -0.0895 |
| unflagged | ma7 | 625549 | 0.3442 | 35.8939 | 0.0018 |
| fully_flagged | persistence | 33846 | 0.6250 | 1144.3979 | 0.5844 |
| partial | persistence | 390605 | 0.4741 | 41.4977 | -0.0420 |
| unflagged | persistence | 625549 | 0.4196 | 43.7544 | -0.0065 |
| fully_flagged | seasonal_naive | 33846 | 0.7342 | 1344.4152 | 0.7106 |
| partial | seasonal_naive | 390605 | 0.4401 | 38.5239 | -0.1109 |
| unflagged | seasonal_naive | 625549 | 0.4256 | 44.3858 | -0.0032 |

### Common Calendar

| group | model | matched | mae | wape | bias |
|---|---|---|---|---|---|
| weekday | ma28 | 750000 | 0.3447 | 38.2801 | 0.0502 |
| weekend | ma28 | 300000 | 0.4934 | 39.7315 | -0.2983 |
| weekday | ma7 | 750000 | 0.3333 | 37.0165 | 0.0886 |
| weekend | ma7 | 300000 | 0.4550 | 36.6385 | -0.2543 |
| weekday | persistence | 750000 | 0.4224 | 46.9111 | 0.0813 |
| weekend | persistence | 300000 | 0.5065 | 40.7899 | -0.2056 |
| weekday | seasonal_naive | 750000 | 0.4046 | 44.9280 | -0.0150 |
| weekend | seasonal_naive | 300000 | 0.5319 | 42.8320 | -0.0335 |

### Common Sales

| group | model | matched | mae | wape | bias |
|---|---|---|---|---|---|
| nonzero | ma28 | 1010058 | 0.3757 | 36.2117 | -0.0781 |
| zero | ma28 | 39942 | 0.6780 | undefined | 0.6780 |
| nonzero | ma7 | 1010058 | 0.3572 | 34.4263 | -0.0352 |
| zero | ma7 | 39942 | 0.6443 | undefined | 0.6443 |
| nonzero | persistence | 1010058 | 0.4427 | 42.6725 | -0.0221 |
| zero | persistence | 39942 | 0.5411 | undefined | 0.5411 |
| nonzero | seasonal_naive | 1010058 | 0.4327 | 41.7082 | -0.0467 |
| zero | seasonal_naive | 39942 | 0.6493 | undefined | 0.6493 |

### Common Volume

| group | model | matched | mae | wape | bias |
|---|---|---|---|---|---|
| high | ma28 | 349524 | 0.6479 | 35.1736 | -0.0610 |
| low | ma28 | 350091 | 0.2362 | 46.9554 | -0.0682 |
| middle | ma28 | 350385 | 0.2779 | 42.7244 | -0.0189 |
| high | ma7 | 349524 | 0.5986 | 32.4958 | -0.0052 |
| low | ma7 | 350091 | 0.2336 | 46.4475 | -0.0188 |
| middle | ma7 | 350385 | 0.2725 | 41.8823 | -0.0040 |
| high | persistence | 349524 | 0.7117 | 38.6323 | 0.0002 |
| low | persistence | 350091 | 0.2901 | 57.6783 | -0.0034 |
| middle | persistence | 350385 | 0.3381 | 51.9732 | 0.0012 |
| high | seasonal_naive | 349524 | 0.6901 | 37.4622 | -0.0137 |
| low | seasonal_naive | 350091 | 0.2897 | 57.5991 | -0.0361 |
| middle | seasonal_naive | 350385 | 0.3435 | 52.8014 | -0.0109 |

### Support

| group | model | matched | mae | wape | bias |
|---|---|---|---|---|---|
| full | ma28 | 1050000 | 0.3872 | 38.7961 | -0.0494 |
| full | ma7 | 1050000 | 0.3681 | 36.8821 | -0.0094 |
| full | persistence | 1050000 | 0.4465 | 44.7349 | -0.0007 |
| full | seasonal_naive | 1050000 | 0.4410 | 44.1828 | -0.0203 |

### Volume

| group | model | matched | mae | wape | bias |
|---|---|---|---|---|---|
| high | ma28 | 349524 | 0.6479 | 35.1736 | -0.0610 |
| low | ma28 | 350091 | 0.2362 | 46.9554 | -0.0682 |
| middle | ma28 | 350385 | 0.2779 | 42.7244 | -0.0189 |
| high | ma7 | 349524 | 0.5986 | 32.4958 | -0.0052 |
| low | ma7 | 350091 | 0.2336 | 46.4475 | -0.0188 |
| middle | ma7 | 350385 | 0.2725 | 41.8823 | -0.0040 |
| high | persistence | 349524 | 0.7117 | 38.6323 | 0.0002 |
| low | persistence | 350091 | 0.2901 | 57.6783 | -0.0034 |
| middle | persistence | 350385 | 0.3381 | 51.9732 | 0.0012 |
| high | seasonal_naive | 349524 | 0.6901 | 37.4622 | -0.0137 |
| low | seasonal_naive | 350091 | 0.2897 | 57.5991 | -0.0361 |
| middle | seasonal_naive | 350385 | 0.3435 | 52.8014 | -0.0109 |

### Prior Exposure

| group | model | matched | mae | wape | bias |
|---|---|---|---|---|---|
| flagged | ma28 | 427993 | 0.4148 | 39.9194 | -0.0504 |
| unflagged | ma28 | 622007 | 0.3682 | 37.9677 | -0.0487 |
| flagged | ma7 | 427993 | 0.3890 | 37.4294 | 0.0001 |
| unflagged | ma7 | 622007 | 0.3537 | 36.4786 | -0.0159 |
| flagged | persistence | 427993 | 0.4849 | 46.6592 | 0.0193 |
| unflagged | persistence | 622007 | 0.4200 | 43.3159 | -0.0144 |
| flagged | seasonal_naive | 427993 | 0.4511 | 43.4101 | -0.0223 |
| unflagged | seasonal_naive | 622007 | 0.4340 | 44.7527 | -0.0188 |

### Calendar

| group | model | matched | mae | wape | bias |
|---|---|---|---|---|---|
| weekday | ma28 | 750000 | 0.3447 | 38.2801 | 0.0502 |
| weekend | ma28 | 300000 | 0.4934 | 39.7315 | -0.2983 |
| weekday | ma7 | 750000 | 0.3333 | 37.0165 | 0.0886 |
| weekend | ma7 | 300000 | 0.4550 | 36.6385 | -0.2543 |
| weekday | persistence | 750000 | 0.4224 | 46.9111 | 0.0813 |
| weekend | persistence | 300000 | 0.5065 | 40.7899 | -0.2056 |
| weekday | seasonal_naive | 750000 | 0.4046 | 44.9280 | -0.0150 |
| weekend | seasonal_naive | 300000 | 0.5319 | 42.8320 | -0.0335 |

### Sales

| group | model | matched | mae | wape | bias |
|---|---|---|---|---|---|
| nonzero | ma28 | 1010058 | 0.3757 | 36.2117 | -0.0781 |
| zero | ma28 | 39942 | 0.6780 | undefined | 0.6780 |
| nonzero | ma7 | 1010058 | 0.3572 | 34.4263 | -0.0352 |
| zero | ma7 | 39942 | 0.6443 | undefined | 0.6443 |
| nonzero | persistence | 1010058 | 0.4427 | 42.6725 | -0.0221 |
| zero | persistence | 39942 | 0.5411 | undefined | 0.5411 |
| nonzero | seasonal_naive | 1010058 | 0.4327 | 41.7082 | -0.0467 |
| zero | seasonal_naive | 39942 | 0.6493 | undefined | 0.6493 |

### Paired daily MAE differences relative to persistence

Negative differences indicate lower absolute error on the same keys. Dates provide a variability summary; these are not independent series-level confidence intervals.

| model | min | mean | max |
|---|---|---|---|
| ma28 | -0.3416 | -0.0593 | 0.0422 |
| ma7 | -0.3376 | -0.0784 | 0.0088 |
| persistence | 0 | 0 | 0 |
| seasonal_naive | -0.2697 | -0.0055 | 0.1004 |

![development metrics](figures/baselines/development-metrics.png)

![development cohorts](figures/baselines/development-groups.png)

Runtime 51.22 seconds. Peak process RSS 831,520,768 bytes. Staged payload 17,906,519 bytes. Analytical input 106,436,287 bytes; available RAM 3,519,561,728 bytes and free disk 16,177,975,296 bytes at start. Baseline kernel seconds exclude shared feature construction and scoring.

| model | seconds |
|---|---|
| persistence | 0.4960 |
| seasonal_naive | 0.4201 |
| ma7 | 0.4441 |
| ma28 | 0.4404 |

Prevalidation mean-sales tertile thresholds: [0.48190476190476195, 0.7809523809523811]. Full training SHA-256: `6706832db892bbae4969c19d87e07975d2543d2ba7d7d4756360654785de5a3d`. Phase 5 and Phase 6 artifact fingerprints and checksums are recorded in the run manifest.

Run manifest physical SHA-256 and logical row fingerprints:

```json
{
  "physical": {
    "frozen.toml": "dd7815cc2cfaf272142959950866fb7696af1aa621652c5d9780c60ceed20ef4",
    "membership.parquet": "cbd7f6fe3ccb73eeb406a0c3daf6c0f38d27d242b1c4d42be8a381ae590c562d",
    "metrics.csv": "f60620eecf1e7742b71b8ba0679b3c02681645b97bac32fe4da25569c85b7dc7",
    "predictions.parquet": "248020eba8270bac11b1909d537bd6a31ec9ef15690f123ea9c0fa726e00090f",
    "scoring.parquet": "061fc3aaa6d2e0dc340afacaf8c8cd77bd947539517878343846b762e8bd826b",
    "targets.parquet": "beb0c4f61e382e739cf30648145a37642ca9f6efd58ce6b5426be81f05288ac6"
  },
  "logical": {
    "membership": "d971568cbfe25fdf4e9b1b50562cbb4dd28a8fd0e77cd9a700db34518319cdd8",
    "predictions": "cd3464990bcc3c5632bc57148f6fc2bbd42dd443f5e8ebd0958e43a54f4dc6a8",
    "targets": "87f70d086ae8ccc1f4ed07dc044ec0df741c5469fa96996af480e975eb329dc1",
    "scoring": "79f68b83dd2e1d438032cbcba659d61bf6abd697abccec7149a64d33a326cd86"
  }
}
```

An earlier guarded attempt stopped before input reads at 1,753,702,400 bytes available RAM. This run proceeded after the preflight measured 3,519,561,728 bytes RAM and 16,177,975,296 bytes free disk, above the configured gates.

![Sample example and empirical error distributions](figures/baselines/sample-errors.png)

Target stockout flags describe fulfilled-sales cohorts. A fully unflagged window is a demand proxy, not proof of uncensored latent demand. These forecasts do not estimate lost sales, food waste, inventory savings or financial impact. Product-level metrics, daily matched error differences, exclusions and additive sufficient statistics remain in each run's `metrics.csv`.

## Frozen design and reproduction

The fold schedule, raw-sales-only registered features, model formulas, fallback hierarchy, scoring eligibility, common-target comparison, metric definitions, cohorts and selection tie-break are pinned in `configs/baselines.toml` and copied into each run. Phase 6 May 9 inference features are checked against the first walk-forward forecasts.

```powershell
.\.venv\Scripts\python.exe scripts\run_baselines.py --scope sample --batch-size 8192
.\.venv\Scripts\python.exe scripts\run_baselines.py --scope development --batch-size 8192
.\.venv\Scripts\python.exe scripts\report_baselines.py data\processed\baselines-v1\sample-dd7815cc2cfa-42af28941b1b-a53d9c61bde0-7afaee18f3a7-a82aa51aefb4 --development data\processed\baselines-v1\development-dd7815cc2cfa-42af28941b1b-6706832db892-18de3f9f9c39-fc58cc5ccf2c
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute notebooks\04_statistical_forecasting_baselines.ipynb --inplace --ExecutePreprocessor.timeout=300
.\.venv\Scripts\python.exe -m pytest --cov --cov-report=term-missing
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
.\.venv\Scripts\python.exe -m pip check
```

To protect the reserved outcome boundary, the development benchmark source is the pinned training file with a date predicate and a projection of keys, hourly sales and stock flags. Full-file SHA-256 checks verify provenance; they do not pass later observations to analysis. Parquet may physically read encoded row groups whose date statistics overlap the predicate, but only batches filtered to May 9–29 enter the daily extension. The sealed `eval.parquet` is never opened.

## Verification evidence

### Offline coverage

The measured pre-hardening baseline was 1,912/1,991 statements (96.0321%), 499/570 branches (87.5439%), and 94.1429% combined. The final run passed 153 tests with 8 real-data tests deselected: 1,971/2,056 statements (95.8658%), 524/602 branches (87.0432%), and 93.8676% combined. The combined value is calculated from covered statement and branch arcs; `pytest-cov` prints it rounded to 94%.

Coverage decreased by 0.2753 percentage points because production scope grew by 65 statements and 32 branches. Covered arcs still increased from 2,411 to 2,495; remaining misses are concentrated in defensive acquisition, input-validation, and failure branches.

| Package scope | Statements | Branches | Combined |
|---|---:|---:|---:|
| Entire `freshmind` package | 95.8658% | 87.0432% | 93.8676% |
| Preprocessing | 98.8710% | 94.8598% | 97.8417% |
| Forecasting | 93.8967% | 78.1250% | 90.2527% |
| Evaluation | 98.5714% | 95.0000% | 97.7778% |

| Module | Statements | Branches | Combined |
|---|---:|---:|---:|
| `forecasting/baselines.py` | 100.0000% | 100.0000% | 100.0000% |
| `forecasting/pipeline.py` | 92.5287% | 73.0769% | 88.0531% |
| `evaluation/benchmark.py` | 98.5714% | 95.0000% | 97.7778% |
| `preprocessing/loading.py` | 98.7952% | 96.1538% | 98.1651% |
| `preprocessing/pipeline.py` | 98.1538% | 90.2174% | 96.4029% |
| `preprocessing/rules.py` | 100.0000% | 100.0000% | 100.0000% |

The 90% combined, 93% statement, 80% overall branch, and 90% preprocessing-package targets are met. The forecasting pipeline's own branch coverage is 73.0769%; uncovered paths are primarily defensive validation and I/O-error alternatives. These remain a limitation and are not hidden by excluding production modules.

### Tests and defects

New offline regressions cover frozen schedule and raw-feature allowlisting, formula and fallback behavior, invalid keys and moving-average support, nonnegative metrics, resource refusal before input reads, Git revision/dirty-state capture, source perturbation, target-label isolation, checksum/count consistency, and interrupted publication preserving prior outputs. Tests exposed ambiguous fallback reasons, acceptance of negative metric values, mutable frozen policy assumptions, and null validation keys; these now fail explicitly. The source-mutation test changes the full-file provenance digest while preserving eligible forecasts.

Safe sample integration command and result:

```powershell
.\.venv\Scripts\python.exe -m pytest -m real_data tests\integration\test_eda_pipeline.py tests\integration\test_preprocessing_real_data.py tests\integration\test_feature_real_data.py tests\integration\test_baseline_real_data.py -k "training_only_figures or seed_42_preprocessing or (published_prefix and sample) or (benchmark_reconciliation and sample)"
```

Result: 4 passed, 2 development-scope cases deselected. This reconciles the 4,200-row/67,200-row sample preprocessing output, training-only EDA, May 8 Phase 6 sample inference, and the sample baseline's independently recomputed predictions and pooled metrics. The real-data dataset split test (opens `eval.parquet`) and complete 90-day sample-membership test (reads beyond May 29) were deliberately not run.

The separate Phase 6 development-prefix feature integration passed 1 test with 1 sample-scope case deselected; it reads and reconciles only the May 8 development cutoff.

The separate full-development baseline reconciliation passed 1 test with 1 sample-scope case deselected. It independently recomputed calendar-date predictions, uniqueness, output counts, and pooled metrics across all 50,000 series and 21 target dates.

### Readiness

The sample run was rebuilt and verified by the executed notebook in a fresh kernel. The full-development run was repeated and returned the same deterministic artifact path after rechecking logical and physical fingerprints. It also completed after a resource recheck passed the configured gate, and an independent real-data test reconciled its predictions and metrics. Sample/development Arrow schemas match; artifact SHA-256 values, logical fingerprints, counts, metrics, and source lineage match both manifests. No later outcomes or evaluation data were examined. Ruff lint/format, `pip check`, and `git diff --check` passed. Phase 7 is complete for observed-sales baselines; model training and Phase 8 remain out of scope.
