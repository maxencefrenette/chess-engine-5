# Give the move-conditioned auxiliary targets more weight

Measure whether stronger reply-policy and afterstate gradients improve the playing network.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| Stronger reply | 833,200 | 59.5 | 2.39464 |
| Stronger afterstate | 833,200 | 59.2 | 2.39201 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| Stronger afterstate | 995 | 664/641/685 | -2.1 (-18.0, +14.4) | Failed |

Kept the incumbent.
