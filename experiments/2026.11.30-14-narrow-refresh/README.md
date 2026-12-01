# Refresh after rolling back FFN width

Test whether returning to the previous 128-wide FFN teacher restores non-regressing self-play at 1,000 visits per move.

| Candidate | Self-play positions | Budget (s) | Policy loss | WDL loss | Total loss |
|---|---:|---:|---:|---:|---:|
| 18 epochs | 937,700 | 3605 | 1.71574 | 0.56358 | 2.27931 |
| 12 epochs | 1,028,500 | 3603 | 1.71941 | 0.56125 | 2.28066 |

Fixed gauntlet over 400 shared opening pairs against the teacher.

| Candidate | W/D/L | nElo (95% CI) |
|---|---:|---:|
| 18 epochs | 299/164/337 | -18.5 (-42.6, +5.6) |
| 12 epochs | 294/155/351 | -26.4 (-50.6, -2.3) |

Selected 18 epochs for an independent non-regression SPRT.

| Test | Pairs | Candidate visits | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---:|---|
| Non-regression [−15, 0] | 3,756 | 800 | 2910/1611/2991 | -6.4 (-16.8, +2.9) | Passed |
