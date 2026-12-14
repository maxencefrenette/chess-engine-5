# Give each pawn file a different embedding by rank

Test whether a shared pawn-file lookup improves play when its projection distinguishes home ranks from advanced ranks.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| 2 rank bands | 825,200 | 58.9 | 2.39439 |
| 4 rank bands | 825,200 | 58.8 | 2.39771 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| 2 rank bands | 785 | 519/505/546 | -5.4 (-23.3, +12.9) | Failed |

Kept the incumbent.
