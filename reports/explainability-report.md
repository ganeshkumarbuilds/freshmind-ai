# Explainable AI results

## Published coverage

- summary_rows: 100,000
- ridge_details: 50,000
- ridge_feature_rows: 900,000
- neural_details: 500
- neural_day_rows: 14,000
- sample_details: 100
- alternate_details: 100

## Global Ridge behavior

| Feature | Mean absolute contribution | Mean signed contribution | Positive fraction |
| --- | ---: | ---: | ---: |
| sales_mean_7 | 0.306321 | 0.070663 | 0.349429 |
| sales_lag_1 | 0.134038 | 0.023631 | 0.359238 |
| weekend | 0.073975 | -0.001085 | 0.285714 |
| sales_lag_7 | 0.059641 | 0.014251 | 0.372762 |
| sales_lag_14 | 0.057825 | 0.015392 | 0.399238 |
| sales_mean_28 | 0.040571 | 0.009710 | 0.347143 |
| sales_sd_28 | 0.032424 | 0.009768 | 0.382000 |
| month | 0.026903 | 0.026903 | 1.000000 |
| sales_count_28 | 0.026855 | -0.026855 | 0.000000 |
| sales_missing_days_28 | 0.026855 | -0.026855 | 0.000000 |
| sales_lag_14_missing | 0.016503 | 0.016503 | 1.000000 |
| sales_lag_7_missing | 0.010502 | 0.010502 | 1.000000 |
| weekday | 0.010405 | 0.000000 | 0.523810 |
| sales_sd_7 | 0.006578 | 0.001335 | 0.455143 |
| day_of_month | 0.006311 | -0.006206 | 0.047619 |
| sales_count_7 | 0.003488 | -0.003488 | 0.000000 |
| sales_missing_days_7 | 0.003488 | -0.003488 | 0.000000 |
| sales_lag_1_missing | 0.000000 | 0.000000 | 0.000000 |

## LSTM counterfactual window diagnostics

| Historical days | Mean absolute IG | Mean absolute ablation | Mean absolute discrepancy |
| ---: | ---: | ---: | ---: |
| 1 | 0.160999 | 0.275149 | 0.117745 |
| 7 | 0.609530 | 0.674834 | 0.081250 |
| 14 | 0.770349 | 0.808923 | 0.041466 |
| 28 | 0.843722 | 0.843862 | 0.001917 |

Primary IG mean absolute residual: 0.00191729. Maximum: 0.03425217. Failed tolerance cases: 0.
Ridge maximum additivity residual: 7.11e-15. Inventory reconciliation residual: 0.

Attributions depend on the chosen baseline and describe model behavior. Inventory quantities are simulated, and latent demand is estimated.
