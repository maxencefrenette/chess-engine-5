# Let the played move attend to several square patterns

Split the auxiliary reply decoder’s move-conditioned query across attention heads, keeping its total width fixed.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| 2 heads | 817,200 | 58.5 | 2.39354 |
| 4 heads | 817,200 | 58.4 | 2.39493 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| 2 heads | 1,164 | 770/774/784 | -0.2 (-14.9, +15.1) | Failed |

Kept the incumbent.
