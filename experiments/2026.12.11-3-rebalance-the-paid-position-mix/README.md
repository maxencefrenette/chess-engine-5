# Rebalance unique positions from each search depth

Vary the 400-visit share of distinct training positions, keeping epochs per position fixed and spending the generation cost difference at the same budget.

| Recipe | 400-visit positions | 800-visit positions | Budget (min) | Held-out loss |
|---|---:|---:|---:|---:|
| Incumbent | 423,000 | 423,000 | 60.9 | 2.38807 |
| 35% at 400 visits | 278,900 | 518,000 | 59.9 | 2.39293 |
| 65% at 400 visits | 567,400 | 305,600 | 59.2 | 2.39126 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| 65% at 400 visits | 637 | 418/405/451 | -8.7 (-28.3, +11.3) | Failed |

Kept the incumbent.
