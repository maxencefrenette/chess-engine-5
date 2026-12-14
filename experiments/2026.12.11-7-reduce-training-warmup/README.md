# Shorten warmup for the move-conditioned model

Test whether the model benefits from spending more early updates at the peak learning rate.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| 1% warmup | 833,200 | 59.3 | 2.39512 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| 1% warmup | 1,395 | 921/941/928 | +1.3 (-12.3, +15.6) | Failed |

Kept the incumbent.
