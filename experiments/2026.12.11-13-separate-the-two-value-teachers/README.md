# Separate the search and outcome value teachers during training

Learn a board-dependent logit correction for search and game-result targets while retaining the mixed WDL prediction for play.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| Separate half | 833,200 | 62.1 | 2.39188 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| Separate half | 524 | 329/354/365 | -13.1 (-34.8, +8.9) | Failed |

Kept the incumbent.
