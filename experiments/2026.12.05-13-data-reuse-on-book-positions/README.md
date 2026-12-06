# Rebalance unique book positions and epochs

Test whether more unique book positions or more training passes improve the 60-minute recipe.

| Epochs | Unique positions | Budget (min) | Held-out total loss |
|---:|---:|---:|---:|
| 17 | 1,161,600 | 59.3 | 2.42193 |
| 24 (baseline) | 1,027,600 | 61.1 | 2.42180 |
| 31 | 891,600 | 60.3 | 2.42617 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| 17 epochs | 180 | 103/102/155 | -59.1 (-96.1, -21.9) | Failed |

Kept the incumbent.
