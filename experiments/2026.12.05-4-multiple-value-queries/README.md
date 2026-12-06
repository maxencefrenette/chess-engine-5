# Pool value features with multiple square queries

Test whether the value head gains from independently pooling different sets of squares.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| 2-queries | 995,400 | 60.1 | 2.42772 |
| 4-queries | 995,400 | 60.3 | 2.43324 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| 2-queries | 921 | 655/508/679 | -3.1 (-19.6, +13.9) | Failed |

Kept the incumbent.
