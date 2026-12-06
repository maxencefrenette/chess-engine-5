# Predict the origin and destination distributions during training

Test whether training each square to predict its share of source and destination visits improves the playing network.

| Auxiliary loss weight | Positions | Budget (min) | Held-out policy loss | Held-out WDL loss | Total loss |
|---:|---:|---:|---:|---:|---:|
| 0 (baseline) | 1,036,000 | 59.5 | 1.85525 | 0.57072 | 2.42597 |
| 0.08 | 1,027,600 | 61.1 | 1.85247 | 0.56933 | 2.42180 |
| 0.25 | 1,027,600 | 61.1 | 1.86137 | 0.56886 | 2.43023 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| weight-0.08 | 500 | 402/272/326 | +32.7 (+11.2, +54.3) | Passed |

Promoted the checkpoint trained with auxiliary loss weight 0.08. The auxiliary head is discarded before inference.

| Visits per move | Fixed pairs | W/D/L | nElo (95% CI) |
|---|---:|---:|---:|
| 200 | 650 | 525/302/473 | +15.7 (-3.2, +34.6) |
| 1 | 5,000 | 3096/3914/2990 | +4.8 (-2.0, +11.6) |
