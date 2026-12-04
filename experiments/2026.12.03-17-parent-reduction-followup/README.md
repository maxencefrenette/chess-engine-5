# Retune the first-play estimate

Test whether changing the penalty for an unvisited child improves search on the interleaved-data checkpoint.

| Candidate | Pairs | W/D/L | nElo (95% CI) |
|---|---:|---:|---:|
| 0.05 | 300 | 167/188/245 | -58.7 (-86.5, -30.8) |
| 0.22 | 300 | 216/170/214 | +1.4 (-26.5, +29.2) |

![Playing strength by first-play reduction](nelo.svg)

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| 0.22 | 983 | 653/639/674 | -2.2 (-18.2, +14.3) | Failed |

Kept the incumbent search.
