# Refresh the interleaved self-play data

Test whether the 400/800-visit recipe produces a stronger successor when the promoted model generates both sources.

| Visits per move | Games | Positions generated | Training positions |
|---:|---:|---:|---:|
| 400 | 11,100 | 1,519,078 | 585,800 |
| 800 | 9,500 | 1,339,482 | 585,800 |

Budget used at 18 epochs was 60.2 minutes.

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| Data refresh | 578 | 401/304/451 | -15.8 (-36.5, +5.2) | Failed |

Kept the incumbent.
