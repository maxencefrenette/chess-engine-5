# Pass more square features to Smolgen

Test whether retaining four or eight features per square before mixing them across the board improves on two at matched inference time.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| compression-4 | 992,800 | 61.6 | 2.44163 |
| compression-8 | 992,800 | 59.8 | 2.44791 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| compression-4 | 482 | 316/295/353 | -14.7 (-37.0, +8.0) | Failed |

Kept the incumbent.
