# Train the afterstate value on more played moves

When the next position was not selected for training, use the known game result as a discounted WDL label for the played move.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| unpaired-0.15 | 829,200 | 59.4 | 2.39313 |
| unpaired-0.5 | 829,200 | 59.1 | 2.39727 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| unpaired-0.15 | 338 | 213/208/255 | -25.2 (-51.9, +1.6) | Failed |

Kept the incumbent.
