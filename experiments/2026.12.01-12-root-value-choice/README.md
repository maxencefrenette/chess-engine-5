# Use value to choose between visited root moves

Choose the move with the best backed-up value among children with at least the stated share of the most-visited child’s visits. The baseline plays the most-visited move.

Fixed gauntlet on 420 shared opening pairs.

| Minimum visit fraction | Visits | W/D/L | nElo (95% CI) |
|---|---:|---:|---:|
| 0.25 | 800 | 370/171/299 | +34.7 (+11.2, +58.2) |
| 0.5 | 800 | 349/188/303 | +23.0 (-0.6, +46.5) |
| 0.75 | 800 | 327/210/303 | +12.7 (-10.8, +36.2) |

![Playing strength by the minimum fraction of the visit leader](nelo.svg)

| Test | Pairs | Candidate visits | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---:|---|
| Gainer · 0.25 | 500 | 800 | 448/220/332 | +47.1 (+25.5, +68.6) | Passed |

Promoted 0.25 in playing search.

On the session’s starting checkpoint, the same rule scored +34.3 (+3.7, +64.8) nElo (95% CI) against visit selection in a separate fixed match of 250 pairs, W/D/L 218/106/176.
