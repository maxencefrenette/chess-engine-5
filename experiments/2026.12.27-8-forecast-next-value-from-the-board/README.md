# Predict the next value from the board alone

Test whether the training-only head can predict the next root WDL from mean square features without seeing the played move.

Shared training seed `3907822299317726115`.

| Arm | Positions | Budget (min) | Policy loss | WDL loss | Total loss |
|---|---:|---:|---:|---:|---:|
| Control | 1,022,983 | 59.2 | 1.80364 | 0.69352 | 2.49716 |
| Candidate | 1,022,983 | 58.9 | 1.80507 | 0.69298 | 2.49806 |

| Test | Pairs | W/D/L | nElo (95% CI) | Result |
|---|---:|---:|---:|---|
| Non-regression | 4,080 | 2645/2787/2728 | -6.6 (-16.8, +2.6) | Passed |

Passed non-regression. Removed the two square lookups, promotion encoding and associated batch inputs. Training finished 18 seconds faster, with a slightly negative point estimate for strength.
