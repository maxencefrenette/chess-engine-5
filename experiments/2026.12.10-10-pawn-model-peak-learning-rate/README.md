# Retune the peak learning rate for the pawn-file model

Test a smaller and a larger AdamW peak learning rate with the two-layer trunk and learned pawn table.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| Incumbent | 846,000 | 60.9 | 2.38807 |
| lr-0.00155 | 833,200 | 59.6 | 2.39176 |
| lr-0.0029 | 833,200 | 59.3 | 2.39035 |

![Held-out loss across peak learning rates](learning-rate.svg)

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| lr-0.0029 | 655 | 425/428/457 | -8.3 (-27.7, +11.5) | Failed |

Kept the incumbent.
