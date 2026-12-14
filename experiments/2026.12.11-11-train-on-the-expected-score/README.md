# Train the playing value on expected score as well as WDL

Add a squared-error term for win probability minus loss probability using the same mixed search and game targets.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| Q weight 0.15 | 840,000 | 60.7 | 2.39279 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| Q weight 0.15 | 690 | 442/465/473 | -7.4 (-26.3, +11.9) | Failed |

Kept the incumbent.
