# Fewer epochs on fresh self-play

Train fresh successors of the 256-wide FFN teacher at 1,000 visits per move. Reinvest fewer epochs in more unique positions within the 60-minute budget.

| Candidate | Self-play positions | Budget (s) | Policy loss | WDL loss | Total loss |
|---|---:|---:|---:|---:|---:|
| 18 epochs (previous) | 888,900 | 3596 | 1.72308 | 0.53605 | 2.25913 |
| 10.5 epochs | 994,000 | 3587 | 1.72643 | 0.53697 | 2.26341 |
| 7 epochs | 1,052,000 | 3598 | 1.73213 | 0.53879 | 2.27092 |
| 14 epochs | 942,000 | 3589 | 1.71639 | 0.53559 | 2.25198 |

Fixed gauntlet over 400 shared opening pairs against the teacher.

| Candidate | W/D/L | nElo (95% CI) |
|---|---:|---:|
| 10.5 epochs | 252/180/368 | -58.7 (-82.9, -34.6) |
| 7 epochs | 236/178/386 | -76.7 (-100.8, -52.6) |
| 14 epochs | 300/176/324 | -12.4 (-36.5, +11.7) |

Selected 14 epochs for an independent non-regression SPRT.

| Test | Pairs | Candidate visits | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---:|---|
| Non-regression [−15, 0] | 1,180 | 800 | 880/496/984 | -15.2 (-29.8, +0.1) | Failed |
