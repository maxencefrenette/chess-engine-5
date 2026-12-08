# Slow the value head relative to the trunk

Test whether a smaller WDL-head learning rate stabilizes value learning while preserving the shared trunk’s learning rate.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| scale-0.25 | 988,000 | 60.5 | 2.43588 |
| scale-0.5 | 988,000 | 60.3 | 2.43667 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| scale-0.25 | 513 | 326/336/364 | -13.9 (-35.9, +8.5) | Failed |

Kept the incumbent.
