# Sparse attacked-piece inputs

Add one active feature on an attacked piece identifying its role and whether it is defended.

| Recipe | Positions | Budget (min) | Total held-out loss | Playing parameters |
|---|---:|---:|---:|---:|
| Incumbent | 868,000 | 59.9 | 2.40311 | 134,563 |
| attacked-piece | 853,400 | 58.5 | 2.40644 | 135,331 |

The match benchmark at batch 256 measured 1.387 ms for the incumbent and 1.387 ms for attacked-piece. Visit ranges were 600–1000 and 600–1000, respectively.

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| attacked-piece | 386 | 232/270/270 | -20.8 (-45.7, +4.4) | Failed |

Kept the incumbent.
