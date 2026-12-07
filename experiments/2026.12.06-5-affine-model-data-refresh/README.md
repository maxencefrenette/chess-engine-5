# Refresh self-play with the affine model

Test the successor trained on self-play from the promoted affine checkpoint under the data-refresh bounds.

The architecture check already generated these games and trained the successor (60.0 budget minutes). This refresh match used new opening pairs.

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| Data refresh | 1,488 | 1016/906/1054 | -3.2 (-16.3, +10.8) | Failed |

Kept the incumbent.
