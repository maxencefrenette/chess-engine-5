# Widen the gap between cheap and deep self-play

Test whether mixing 300- and 1,000-visit targets improves on the incumbent at equal training budget using the same teacher and book openings.

| Visits per move | Games | Positions generated | Training positions |
|---:|---:|---:|---:|
| 300 | 11,100 | 1,388,317 | 489,300 |
| 1000 | 9,500 | 1,281,645 | 489,300 |

Total training budget was 60.9 minutes.

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| Gainer | 521 | 348/309/385 | -13.0 (-34.7, +8.9) | Failed |

Kept the incumbent.
