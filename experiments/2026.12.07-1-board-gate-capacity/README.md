# Vary the capacity of the board-wide gate

Test whether adding capacity to the per-board channel gate improves strength at time-matched inference.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| width-32 | 999,800 | 60.1 | 2.44587 |
| width-128 | 999,800 | 60.4 | 2.43684 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| width-128 | 419 | 276/246/316 | -18.7 (-42.9, +5.6) | Failed |

Kept the incumbent.
