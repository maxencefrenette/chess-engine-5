# Delay the start of learning-rate decay

Test whether a sustained peak learning rate followed by a shorter decay improves on starting the decay immediately after warmup.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| plateau-0.35 | 996,000 | 60.1 | 2.43643 |
| plateau-0.6 | 996,000 | 60.0 | 2.43646 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| plateau-0.35 | 821 | 549/518/575 | -4.6 (-21.9, +13.3) | Failed |

Kept the incumbent.
