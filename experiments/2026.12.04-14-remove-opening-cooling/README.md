# Use one temperature for book self-play

Test whether book openings make the early high-temperature phase of self-play unnecessary.

Generated 2,613,723 positions from 20,600 matched book openings at a constant temperature of 0.5. The first move followed a most-visited move in 79.0% of these games, versus 57.7% with cooling.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| Constant temperature | 1,077,800 | 59.6 | 2.46902 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| Non-regression | 3,158 | 2219/1823/2274 | -5.9 (-16.7, +3.8) | Passed |

Promoted constant-temperature self-play.
