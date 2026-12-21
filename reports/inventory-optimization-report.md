# Inventory optimization results

All costs and stock quantities are simulation inputs and outputs in normalized units.

| Demand world | Policy | Targets | Shortage | Surplus | Fill rate % | Simulated cost | Change vs A-point % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| observed_sales_window | A-point | 700,000 | 102,086.83 | 141,170.88 | 85.4674 | 447,431.36 | 0.0000 |
| observed_sales_window | DL-B-point | 700,000 | 99,390.09 | 144,110.92 | 85.8513 | 442,281.18 | -1.1511 |
| observed_sales_window | MA7-point | 700,000 | 116,006.23 | 140,304.12 | 83.4859 | 488,322.81 | 9.1392 |
| observed_sales_window | A-optimized | 700,000 | 58,800.63 | 224,824.57 | 91.6294 | 401,226.46 | -10.3267 |
| observed_sales_window | DL-B-optimized | 700,000 | 62,135.40 | 214,406.51 | 91.1547 | 400,812.71 | -10.4192 |
| unflagged_proxy | A-point | 424,812 | 56,235.39 | 84,293.80 | 86.3270 | 252,999.98 | 0.0000 |
| unflagged_proxy | DL-B-point | 424,812 | 58,243.18 | 76,495.26 | 85.8388 | 251,224.81 | -0.7016 |
| unflagged_proxy | MA7-point | 424,812 | 64,600.99 | 84,113.60 | 84.2930 | 277,916.58 | 9.8485 |
| unflagged_proxy | A-optimized | 424,812 | 32,469.14 | 136,020.81 | 92.1055 | 233,428.24 | -7.7359 |
| unflagged_proxy | DL-B-optimized | 424,812 | 36,532.12 | 118,699.24 | 91.1176 | 228,295.60 | -9.7646 |
| reconstructed_demand | A-point | 700,000 | 126,799.06 | 113,260.41 | 83.2074 | 493,657.60 | 0.0000 |
| reconstructed_demand | DL-B-point | 700,000 | 115,175.28 | 107,273.42 | 84.7468 | 452,799.26 | -8.2767 |
| reconstructed_demand | MA7-point | 700,000 | 141,437.10 | 113,112.29 | 81.2688 | 537,423.60 | 8.8657 |
| reconstructed_demand | A-optimized | 700,000 | 74,790.74 | 188,191.98 | 90.0951 | 412,564.21 | -16.4271 |
| reconstructed_demand | DL-B-optimized | 700,000 | 71,692.35 | 171,340.76 | 90.5055 | 386,417.80 | -21.7235 |
| lower_demand | A-point | 700,000 | 108,873.46 | 130,187.61 | 84.8837 | 456,808.00 | 0.0000 |
| lower_demand | DL-B-point | 700,000 | 102,297.01 | 129,247.94 | 85.7968 | 436,138.96 | -4.5247 |
| lower_demand | MA7-point | 700,000 | 123,104.43 | 129,632.41 | 82.9078 | 498,945.69 | 9.2244 |
| lower_demand | A-optimized | 700,000 | 63,249.71 | 211,503.74 | 91.2182 | 401,252.88 | -12.1616 |
| lower_demand | DL-B-optimized | 700,000 | 63,854.61 | 198,355.82 | 91.1342 | 389,919.64 | -14.6426 |
| upper_demand | A-point | 700,000 | 195,451.05 | 94,462.05 | 76.8022 | 680,815.21 | 0.0000 |
| upper_demand | DL-B-point | 700,000 | 182,536.21 | 87,183.99 | 78.3350 | 634,792.64 | -6.7599 |
| upper_demand | MA7-point | 700,000 | 210,494.71 | 94,719.54 | 75.0167 | 726,203.68 | 6.6668 |
| upper_demand | A-optimized | 700,000 | 130,712.51 | 156,663.39 | 84.4859 | 548,800.92 | -19.3906 |
| upper_demand | DL-B-optimized | 700,000 | 125,744.03 | 137,942.09 | 85.0756 | 515,174.19 | -24.3298 |

## Calibration diagnostics (in-sample)

| Model | View | Nominal | Empirical coverage | Mean width | Median width | Pinball |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A | observed | 0.80 | 0.8000 | 1.0236 | 0.9754 | 0.0842 |
| A | observed | 0.90 | 0.9000 | 1.3822 | 1.2731 | 0.0531 |
| A | observed | 0.95 | 0.9500 | 1.7191 | 1.5112 | 0.0323 |
| A | proxy | 0.80 | 0.8000 | 0.9694 | 0.9452 | 0.0767 |
| A | proxy | 0.90 | 0.9000 | 1.2893 | 1.2185 | 0.0477 |
| A | proxy | 0.95 | 0.9501 | 1.5884 | 1.4774 | 0.0287 |
| DL-B | observed | 0.80 | 0.8000 | 1.0449 | 0.9756 | 0.0874 |
| DL-B | observed | 0.90 | 0.9000 | 1.4213 | 1.2358 | 0.0559 |
| DL-B | observed | 0.95 | 0.9500 | 1.7830 | 1.5242 | 0.0344 |
| DL-B | proxy | 0.80 | 0.8000 | 0.9518 | 0.9188 | 0.0754 |
| DL-B | proxy | 0.90 | 0.9001 | 1.2658 | 1.1745 | 0.0474 |
| DL-B | proxy | 0.95 | 0.9501 | 1.5649 | 1.4432 | 0.0289 |

June 6 unlabeled model-series recommendations: 100,000.

The full metrics artifact includes all cost and starting inventory sensitivities, cohorts, and additive quantity/cost totals.
