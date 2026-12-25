# Predict the next WDL without predicting the reply

Test whether the move-conditioned WDL head can replace joint prediction of the opponent’s policy and WDL.

Seed `8381108638615296769`.

| Arm | Positions | Budget (min) | Held-out loss |
|---|---:|---:|---:|
| Control | 908,273 | 60.3 | 2.416970 |
| Treatment | 933,402 | 60.2 | 2.414234 |

| Test | Pairs | W/D/L | nElo (95% CI) | Result |
|---|---:|---:|---:|---|
| Candidate | 320 | 241/201/198 | +27.4 (-0.2, +54.8) | Passed |

Passed non-regression. Removed the reply policy and kept the WDL head. Training time per position fell 6.8% in the benchmark, allowing 25,129 more positions.
