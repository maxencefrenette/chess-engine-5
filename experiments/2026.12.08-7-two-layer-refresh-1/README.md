# Refresh two-layer self-play, generation 1

Test whether fresh 400- and 800-visit self-play from the current checkpoint improves its successor.

| Visits | Games | Positions generated | Training positions |
|---:|---:|---:|---:|
| 400 | 11,100 | 1,625,434 | 416,600 |
| 800 | 9,500 | 1,394,331 | 416,600 |

Training used 20 epochs and 60.2 budget minutes.

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| Data refresh | 287 | 174/173/227 | -37.8 (-67.1, -8.3) | Failed |

The policy regression was visible on both 800-visit holdouts. On the same 8,296 sampled fresh positions, policy loss was 1.8166 for the teacher and 1.8374 for the successor. On 8,070 positions from the previous holdout it was 1.8263 and 1.8416, respectively.

Kept the teacher.
