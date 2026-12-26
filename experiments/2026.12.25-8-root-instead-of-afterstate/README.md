# Predict the current root instead of the next one

Test whether predicting the current root WDL from mean square features can replace predicting the next root WDL from the played move and board.

Seed `1712310831380793666`.

| Arm | Positions | Budget (min) | Held-out loss |
|---|---:|---:|---:|
| Control | 940,864 | 59.8 | 2.403197 |
| Treatment | 940,864 | 59.4 | 2.402327 |

| Test | Pairs | W/D/L | nElo (95% CI) | Result |
|---|---:|---:|---:|---|
| Candidate | 1,768 | 1152/1115/1269 | -11.9 (-24.1, +1.2) | Failed |

The simpler head saved 27 seconds of training time but failed non-regression. Kept the move-conditioned head.
