# Refresh the interleaved self-play data

Test whether the 400/800-visit recipe produces a stronger successor when the promoted model generates both sources.

| Visits per move | Games | Positions generated | Training positions |
|---:|---:|---:|---:|
| 400 | 11,100 | 1,436,637 | 521,600 |
| 800 | 9,500 | 1,253,023 | 521,600 |

Budget used at the configured epoch count was 60.3 minutes.

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| Data refresh | 131 | 123/72/67 | +96.9 (+53.0, +140.7) | Passed |

Promoted the successor.

At one visit per move, the successor scored 1821/2544/1635 W/D/L over 3,000 fixed pairs, +14.6 (+5.8, +23.4) nElo (95% CI).
