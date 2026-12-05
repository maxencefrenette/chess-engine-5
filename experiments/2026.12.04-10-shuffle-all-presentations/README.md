# Shuffle all scheduled training examples together

Test whether one shuffle over all scheduled presentations can replace the per-source streams and round-by-round mixing.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| global-shuffle | 1,056,200 | 60.6 | 2.41778 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| global-shuffle | 934 | 595/589/684 | -18.1 (-34.7, -1.1) | Failed |

Kept the incumbent.
