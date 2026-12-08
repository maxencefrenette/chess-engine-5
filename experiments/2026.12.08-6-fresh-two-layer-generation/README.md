# Refresh the two-layer recipe on fresh self-play

Test whether the current two-layer recipe produces a stronger successor on newly generated self-play within 60 budget minutes.

| Visits | Games | Positions generated | Training positions |
|---:|---:|---:|---:|
| 400 | 11,100 | 1,559,492 | 418,800 |
| 800 | 9,500 | 1,374,123 | 418,800 |

Training used 20 epochs and 60.1 budget minutes.

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| Data refresh | 232 | 178/166/120 | +53.4 (+20.6, +86.1) | Passed |

Promoted the successor.
