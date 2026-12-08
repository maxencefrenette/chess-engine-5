# Measure policy and WDL learning throughout training

Measure both held-out losses on the same positions throughout the incumbent recipe to check for late overfitting or stalled optimization.

The same 11,978 held-out positions were evaluated at each checkpoint. Training values are epoch means.

| Epoch | Train policy | Held-out policy | Train WDL | Held-out WDL |
|---:|---:|---:|---:|---:|
| 1 | 2.21633 | 2.02954 | 0.70842 | 0.65401 |
| 3 | 1.91472 | 1.92620 | 0.64236 | 0.62805 |
| 6 | 1.87760 | 1.89004 | 0.63332 | 0.62481 |
| 12 | 1.84583 | 1.86292 | 0.62454 | 0.61384 |
| 18 | 1.81797 | 1.83789 | 0.61698 | 0.61813 |
| 21 | 1.80693 | 1.82994 | 0.61419 | 0.60820 |
| 24 | 1.80133 | 1.82696 | 0.61262 | 0.60917 |

Full held-out losses at the last step were 1.82718 policy and 0.60964 WDL. The instrumented run used 60.1 budget minutes.

Held-out policy loss fell at every measured checkpoint. WDL loss fluctuated late in training and reached its lowest measured value at epoch 21.
