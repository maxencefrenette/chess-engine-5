# Calibrate the search WDL teacher to game results

Fit draw odds and conditional win odds against final results in the selected training positions of each self-play source. Use the fitted mapping before mixing search WDL with the outcome.

On the incumbent dataset, fitting on the training split lowered held-out game-outcome cross-entropy from 0.554 to 0.536 on the 800-visit source. The calibrated student and incumbent have different WDL training targets.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| calibrated | 996,000 | 60.0 | 2.41994 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| calibrated | 5,630 | 3886/3625/3749 | +7.1 (-2.0, +16.8) | Failed |

Kept the incumbent.
