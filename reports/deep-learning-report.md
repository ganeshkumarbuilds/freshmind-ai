# Deep learning forecasting results

| View | Model | Targets | WAPE % | MAE | RMSE | MAPE % | Bias | Coverage % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | A | 1,050,000 | 35.4420 | 0.353721 | 0.635451 | 56.2135 | 0.011026 | 100.00 |
| unflagged_proxy | A | 625,549 | 34.0437 | 0.326455 | 0.544096 | 56.0294 | 0.020062 | 100.00 |
| all | B | 1,050,000 | 37.1048 | 0.370316 | 0.669361 | 59.6493 | 0.084293 | 100.00 |
| unflagged_proxy | B | 625,549 | 34.1280 | 0.327263 | 0.533594 | 56.7852 | 0.063130 | 100.00 |
| all | C | 1,050,000 | 38.8493 | 0.387726 | 0.684197 | 64.5331 | 0.112208 | 100.00 |
| unflagged_proxy | C | 625,549 | 35.6447 | 0.341808 | 0.543965 | 61.2946 | 0.086324 | 100.00 |
| all | DL-A | 1,050,000 | 34.5181 | 0.344500 | 0.634438 | 52.4562 | -0.046640 | 100.00 |
| unflagged_proxy | DL-A | 625,549 | 33.2396 | 0.318744 | 0.543956 | 52.8751 | -0.042531 | 100.00 |
| all | DL-B | 1,050,000 | 35.0607 | 0.349915 | 0.651407 | 55.4924 | 0.033909 | 100.00 |
| unflagged_proxy | DL-B | 625,549 | 32.1576 | 0.308369 | 0.511951 | 53.4371 | 0.009892 | 100.00 |
| all | MA7 | 1,050,000 | 36.8821 | 0.368094 | 0.672385 | 56.9166 | -0.009352 | 100.00 |
| unflagged_proxy | MA7 | 625,549 | 35.8939 | 0.344197 | 0.585564 | 57.7841 | 0.001787 | 100.00 |

## Training and resource evidence

| Fit | Rows | Series | Epochs | Fit seconds | Inference and parity seconds | Sampled RSS bytes | Model bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| development-DL-A-fold-0 | 3,100,000 | 50,000 | 2 | 775.27 | 1.25 | 493,068,288 | 32,384 |
| development-DL-A-fold-1 | 2,050,000 | 50,000 | 2 | 392.49 | 26.90 | 470,507,520 | 32,384 |
| development-DL-A-fold-2 | 2,400,000 | 50,000 | 2 | 269.50 | 14.98 | 478,588,928 | 32,384 |
| development-DL-A-fold-3 | 2,750,000 | 50,000 | 2 | 200.08 | 9.34 | 495,149,056 | 32,384 |
| development-DL-B-fold-0 | 3,100,000 | 50,000 | 2 | 238.17 | 1.55 | 470,069,248 | 32,384 |
| development-DL-B-fold-1 | 2,050,000 | 50,000 | 2 | 245.65 | 13.82 | 465,514,496 | 32,384 |
| development-DL-B-fold-2 | 2,400,000 | 50,000 | 2 | 313.87 | 10.77 | 490,164,224 | 32,384 |
| development-DL-B-fold-3 | 2,750,000 | 50,000 | 2 | 198.03 | 14.47 | 494,399,488 | 32,384 |

May 30 unlabeled inference rows: 100,000.

## Adoption decision

- DL-A: retain Ridge; relative WAPE improvement 2.6068% against A on all.
- DL-B: adopt; relative WAPE improvement 5.7734% against B on unflagged_proxy.
