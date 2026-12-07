# Reduce visits in the cheaper self-play source

Test whether 300 visits in the cheap source can buy enough additional positions to outperform 400 visits alongside the 800-visit source.

| Visits per move | Games | Positions generated | Training positions |
|---:|---:|---:|---:|
| 300 | 11,100 | 1,508,801 | 525,200 |
| 800 | 9,500 | 1,322,990 | 525,200 |

Comparing the first move from the same book openings, 300 visits changed the move in 9.0% of games relative to 400 visits. The 800-visit source reproduced the original first move in 100.0% of games. Reducing the budget to 300 visits redistributed an average of 5.0% of root visit probability on those openings.

Total training budget was 58.5 minutes.

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| Gainer | 502 | 335/298/371 | -13.8 (-35.7, +8.5) | Failed |

Kept the incumbent.
