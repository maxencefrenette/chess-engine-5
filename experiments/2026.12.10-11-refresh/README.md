# Refresh the interleaved self-play data

Test whether the 400/800-visit recipe produces a stronger successor when the promoted model generates both sources.

| Visits per move | Games | Positions generated | Training positions |
|---:|---:|---:|---:|
| 400 | 11,100 | 1,693,588 | 412,800 |
| 800 | 9,500 | 1,464,593 | 412,800 |

Budget used at the configured epoch count was 59.6 minutes.

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| Data refresh | 401 | 241/269/292 | -25.3 (-50.1, -0.3) | Failed |

Kept the incumbent.
