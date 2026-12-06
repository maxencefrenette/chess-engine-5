# Spend fewer self-play visits in decided positions

Test whether ending self-play search at half its nominal budget when the absolute root value reaches 0.9 buys enough extra training positions to improve strength.

| Visits per move | Games | Positions generated | Training positions |
|---:|---:|---:|---:|
| 400 | 11,100 | 1,388,513 | 600,400 |
| 800 | 9,500 | 1,244,076 | 600,400 |

Total training budget was 58.7 minutes.

| Nominal visits | Positions ending early | Mean root visits |
|---:|---:|---:|
| 400 | 38.3% | 325.2 |
| 800 | 35.5% | 660.7 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| Gainer | 335 | 213/199/258 | -25.6 (-52.4, +1.4) | Failed |

Kept the incumbent.
