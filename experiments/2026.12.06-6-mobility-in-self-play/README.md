# Apply mobility-adjusted exploration in self-play

Test whether scaling root exploration with the number of legal moves produces a stronger model from self-play.

| Visits per move | Games | Positions generated | Training positions |
|---:|---:|---:|---:|
| 400 | 11,100 | 1,548,234 | 505,600 |
| 800 | 9,500 | 1,371,233 | 505,600 |

Comparing the first move from the same book openings, the change selected a different move in 3.2% of 400-visit games and 2.8% of 800-visit games. On those openings, mobility scaling redistributed an average of 1.7% of root visit probability at each depth.

Total training budget was 61.5 minutes.

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| Gainer | 473 | 309/287/350 | -15.9 (-38.9, +7.3) | Failed |

Kept the incumbent.
