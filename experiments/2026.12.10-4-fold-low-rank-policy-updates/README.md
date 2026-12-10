# Fold low-rank training updates into the policy projections

Train a low-rank residual alongside the policy query and key matrices, folding it into each dense weight after every step so playing costs stay the same.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| Incumbent | 847,400 | 58.9 | 2.40654 |
| rank-8 | 838,800 | 58.9 | 2.40386 |
| rank-24 | 838,800 | 58.6 | 2.40432 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| rank-8 | 344 | 198/249/241 | -25.0 (-51.5, +1.8) | Failed |

Kept the incumbent.
