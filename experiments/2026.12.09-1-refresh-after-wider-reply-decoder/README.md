# Refresh self-play after widening the reply decoder

Test whether the promoted recipe produces a stronger successor when faster inference pays for more training positions.

| Visits | Games | Positions generated | Training positions |
|---:|---:|---:|---:|
| 400 | 11,100 | 1,614,017 | 434,000 |
| 800 | 9,500 | 1,393,579 | 434,000 |

Training used 20 epochs and 59.9 budget minutes.

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| Data refresh | 1,254 | 900/776/832 | +9.6 (-5.3, +23.9) | Passed |

Promoted the successor.

## Held-out cross-check

Scored the same positions with both checkpoints, sampling every seventeenth held-out position from each 800-visit dataset.

| Holdout | Positions | Teacher policy loss | Successor policy loss | Teacher WDL loss | Successor WDL loss |
|---|---:|---:|---:|---:|---:|
| Teacher dataset | 8,070 | 1.8316 | 1.8437 | 0.5978 | 0.5952 |
| Successor dataset | 8,186 | 1.8176 | 1.8352 | 0.5719 | 0.5718 |
