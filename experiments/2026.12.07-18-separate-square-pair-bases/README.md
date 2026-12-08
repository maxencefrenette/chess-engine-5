# Give each attention head its own square-pair basis

Test whether head-specific Smolgen projections can buy extra parameters at the same multiply count.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| independent-bases | 976,800 | 59.8 | 2.45047 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| independent-bases | 194 | 118/103/167 | -53.9 (-89.6, -18.1) | Failed |

Kept the incumbent.
