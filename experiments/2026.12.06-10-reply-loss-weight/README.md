# Tune reply prediction supervision

Test whether changing the weight of the training-only reply prediction improves strength.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| weight-0.075 | 996,000 | 60.2 | 2.43650 |
| weight-0.3 | 996,000 | 60.0 | 2.44094 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| weight-0.075 | 4,661 | 3228/2970/3124 | +6.9 (-2.3, +16.8) | Failed |

Kept the incumbent.
