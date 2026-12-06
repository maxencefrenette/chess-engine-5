# Use the parent value for unvisited self-play moves

Test whether self-play produces stronger training targets when each unvisited move starts at its parent’s value minus 0.15 (floored at −1) instead of zero.

| Visits per move | Games | Positions generated | Training positions |
|---:|---:|---:|---:|
| 400 | 11,100 | 1,537,996 | 513,200 |
| 800 | 9,500 | 1,322,583 | 513,200 |

Total training budget was 61.0 minutes.

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| Gainer | 1,614 | 1189/962/1077 | +12.5 (-1.0, +25.3) | Passed |

Promoted the new self-play recipe and checkpoint.

At one visit per move, the two checkpoints scored 2390/3249/2361 W/D/L over 4,000 fixed pairs, +1.7 (-6.0, +9.3) nElo (95% CI) for the candidate.
