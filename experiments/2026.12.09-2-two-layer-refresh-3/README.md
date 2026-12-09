# Refresh two-layer self-play, generation 3

Test whether fresh 400- and 800-visit self-play from the current checkpoint improves its successor.

| Visits | Games | Positions generated | Training positions |
|---:|---:|---:|---:|
| 400 | 11,100 | 1,623,087 | 432,600 |
| 800 | 9,500 | 1,420,008 | 432,600 |

Training used 20 epochs and 59.9 budget minutes.

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| Data refresh | 376 | 237/225/290 | -27.6 (-53.2, -1.7) | Failed |

Kept the teacher.

## Held-out cross-check

Scored the same positions with both checkpoints, sampling every seventeenth held-out position from each 800-visit dataset.

| Holdout | Positions | Teacher policy loss | Successor policy loss | Teacher WDL loss | Successor WDL loss |
|---|---:|---:|---:|---:|---:|
| Teacher dataset | 8,186 | 1.8352 | 1.8416 | 0.5718 | 0.5705 |
| Successor dataset | 8,289 | 1.8373 | 1.8549 | 0.5823 | 0.5833 |

The [previous refresh](../2026.12.09-1-refresh-after-wider-reply-decoder/README.md) passed its match. On their respective fresh holdouts, both successors increased policy loss by 0.0176 relative to their teacher.
