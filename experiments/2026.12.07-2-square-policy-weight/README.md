# Retune auxiliary square prediction

Test whether adjusting the weight of origin and destination supervision improves playing strength.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| weight-0.04 | 996,000 | 60.4 | 2.43593 |
| weight-0.13 | 996,000 | 60.2 | 2.44111 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| weight-0.04 | 2,289 | 1568/1466/1544 | +4.7 (-6.2, +16.5) | Failed |

Kept the incumbent.
