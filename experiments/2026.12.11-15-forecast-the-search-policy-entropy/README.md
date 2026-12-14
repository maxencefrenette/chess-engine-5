# Predict how concentrated the search policy will be

Supervise pooled board features with the entropy of the root visit distribution using a training-only scalar head.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| Entropy weight 0.08 | 833,200 | 60.4 | 2.39436 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| Entropy weight 0.08 | 426 | 259/293/300 | -18.4 (-42.4, +5.8) | Failed |

Kept the incumbent.
