# Restrict auxiliary policy supervision to legal squares

Test whether predicting the origin and destination among the legal choices improves on predicting them among all 64 squares.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| legal-squares | 1,002,000 | 60.3 | 2.42945 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| legal-squares | 210 | 125/121/174 | -47.9 (-81.8, -13.8) | Failed |

Kept the incumbent.
