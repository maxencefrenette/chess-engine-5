# Raise the final learning rate for the pawn-file model

Test a higher cosine floor to retain larger updates late in the training run.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| floor-0.2 | 833,200 | 59.3 | 2.39801 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| floor-0.2 | 304 | 165/237/206 | -29.5 (-57.7, -1.1) | Failed |

Kept the incumbent.
