# Tune self-play move sampling

Test whether a slightly higher move-sampling temperature generates stronger training data at the same budget.

| Visits per move | Games | Positions generated | Training positions |
|---:|---:|---:|---:|
| 400 | 11,100 | 1,560,383 | 484,400 |
| 800 | 9,500 | 1,363,566 | 484,400 |

Comparing the first move from the same book openings, the change selected a different move in 12.6% of 400-visit games and 10.7% of 800-visit games. Across all 20,600 games, the self-play draw rate went from 24.8% to 19.2%.

Total training budget was 60.7 minutes.

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| Gainer | 395 | 244/261/285 | -20.3 (-45.0, +4.7) | Failed |

Kept the incumbent.
