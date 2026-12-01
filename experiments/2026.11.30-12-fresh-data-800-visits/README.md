# Cheaper self-play with the wider teacher

Test whether reducing self-play from 1,000 to 800 visits per move lets the wider teacher train a stronger successor within 60 minutes.

Self-play cost fell from 3.02 to 2.48 ms per position. At 18 epochs, that bought 1,026,300 unique training positions, up from 888,900 at 1,000 visits.

| Candidate | Self-play positions | Budget (s) | Policy loss | WDL loss | Total loss |
|---|---:|---:|---:|---:|---:|
| 12 epochs | 1,137,300 | 3603 | 1.70888 | 0.54565 | 2.25452 |
| 18 epochs | 1,026,300 | 3590 | 1.70749 | 0.54284 | 2.25033 |

Fixed gauntlet over 400 shared opening pairs against the teacher.

| Candidate | W/D/L | nElo (95% CI) |
|---|---:|---:|
| 12 epochs | 322/159/319 | +1.4 (-22.7, +25.5) |
| 18 epochs | 347/182/271 | +38.0 (+13.9, +62.1) |

Selected 18 epochs for an independent non-regression SPRT.

| Test | Pairs | Candidate visits | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---:|---|
| Non-regression [−15, 0] | 189 | 800 | 183/69/126 | +54.4 (+18.5, +90.2) | Passed |
