# Train fewer epochs on the refreshed data

Test whether spending the refresh budget on more unique positions and fewer passes can beat the incumbent.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| 20 epochs (refresh) | 832,600 | 60.0 | 2.43298 |
| 14 epochs | 974,000 | 59.6 | 2.42844 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| 14 epochs vs incumbent | 716 | 462/479/491 | -6.6 (-25.1, +12.3) | Failed |

Kept the incumbent.

The incumbent had the lowest loss on both datasets. Each column uses the same held-out games for all three checkpoints.

| Checkpoint | Previous data loss | Refreshed data loss |
|---|---:|---:|
| Incumbent | 2.39128 | 2.40770 |
| 20-epoch refresh | 2.40562 | 2.43298 |
| 14-epoch refresh | 2.40392 | 2.42844 |
