# Predict the origin and destination of the reply

Test whether training square features to forecast the opponent’s next move distribution improves playing strength. Reply targets use adjacent positions already selected for training.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| weight-0.04 | 1,000,000 | 61.5 | 2.42383 |
| weight-0.12 | 1,000,000 | 61.7 | 2.42779 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| weight-0.04 | 400 | 254/251/295 | -19.7 (-44.2, +5.0) | Failed |

Kept the incumbent.
