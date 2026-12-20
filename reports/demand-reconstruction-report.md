# Demand reconstruction results

Selected method: median. All quantities are normalized units. Estimates are latent-demand scenarios.

## Reconstruction totals

- observed: 2.87621e+06
- estimated: 3.17174e+06
- lost: 295,535
- flagged: 1.04661e+07
- reconstructed: 2.38419e+06
- hourly_rows: 5.04e+07
- daily_rows: 3.15e+06

## Synthetic inner validation

| Method | WAPE % | MAE | RMSE | Bias | Interval coverage % |
| --- | ---: | ---: | ---: | ---: | ---: |
| none | 76.1511 | 0.055871 | 0.126502 | -0.055871 | 61.0365 |
| median | 71.3048 | 0.052315 | 0.105006 | -0.021164 | 78.3109 |
| hierarchical | 71.4336 | 0.052410 | 0.105011 | -0.021031 | 78.5029 |
| contextual | 85.3970 | 0.062655 | 0.112060 | -0.002927 | 58.6372 |

## Full-population matched forecasts

| View | Experiment | Targets | WAPE % | MAE | RMSE | MAPE % | Bias | Coverage % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | A | 1,050,000 | 35.4420 | 0.353721 | 0.635451 | 56.2135 | 0.011026 | 100.00 |
| unflagged_proxy | A | 625,549 | 34.0437 | 0.326455 | 0.544096 | 56.0294 | 0.020062 | 100.00 |
| all | B | 1,050,000 | 37.1048 | 0.370316 | 0.669361 | 59.6493 | 0.084293 | 100.00 |
| unflagged_proxy | B | 625,549 | 34.1280 | 0.327263 | 0.533594 | 56.7852 | 0.063130 | 100.00 |
| all | C | 1,050,000 | 38.8493 | 0.387726 | 0.684197 | 64.5331 | 0.112208 | 100.00 |
| unflagged_proxy | C | 625,549 | 35.6447 | 0.341808 | 0.543965 | 61.2946 | 0.086324 | 100.00 |

Provisional demand-aware candidate: B. May 30 unlabeled forecasts: 150,000.

Reconstruction artifact: `data/processed/reconstruction-v1/development-2f3e5fabb1-94e951c371`.

Evaluation artifact: `data/processed/reconstruction-v1/forecast-development-features-development-2f3e5fabb1-94e951c371/evaluation`.

Fully unflagged sales are an imperfect demand proxy. The development folds have been examined previously. Historical quantile scenarios are empirical sensitivity ranges. True lost demand remains unobserved.

