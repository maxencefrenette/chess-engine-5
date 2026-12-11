# Refresh self-play with the pawn-file model

Test whether the 400/800-visit recipe produces a stronger successor when the promoted model generates both sources.

| Visits per move | Games | Positions generated | Training positions |
|---:|---:|---:|---:|
| 400 | 11,100 | 1,670,607 | 429,200 |
| 800 | 9,500 | 1,439,804 | 429,200 |

Trained from scratch for 20 epochs on 858,400 positions, up from 847,400. Training and charged generation used 59.7 budget minutes.

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| Data refresh | 3,380 | 2323/2204/2233 | +3.9 (-6.8, +13.5) | Passed |

Promoted the successor.

On every seventeenth held-out position from each dataset, both checkpoints were scored against the same targets.

| Held-out games from | Positions | Teacher policy | Successor policy | Teacher WDL | Successor WDL |
|---|---:|---:|---:|---:|---:|
| Teacher data | 8,186 | 1.8339 | 1.8427 | 0.5737 | 0.5711 |
| Fresh self-play | 8,618 | 1.8049 | 1.8241 | 0.5653 | 0.5621 |
