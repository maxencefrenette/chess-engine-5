# Account for uncertainty when choosing a move

Test whether penalizing noisy root values helps search choose between moves with different visit counts. Subtract `c × √((1 − D − Q²) / N)` after blending in the strongest reply. Q is the mean score, D is the draw probability, and N is the move’s visit count. The table lists the penalty coefficient and minimum visit fraction.

| Candidate | Pairs | W/D/L | nElo (95% CI) |
|---|---:|---:|---:|
| 0.5 at 0.25 | 300 | 219/191/190 | +24.1 (-3.8, +51.9) |
| 1 at 0.25 | 300 | 245/180/175 | +56.1 (+28.2, +83.9) |
| 1 at 0.1 | 300 | 243/175/182 | +48.2 (+20.3, +76.0) |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| 1 at 0.25 | 2,017 | 1478/1200/1356 | +11.0 (-1.4, +22.5) | Passed |

Promoted 1 at 0.25 in playing search.
