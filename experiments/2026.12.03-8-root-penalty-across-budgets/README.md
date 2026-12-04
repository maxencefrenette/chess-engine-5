# Check the root penalty at the evaluation endpoints

Measure the effect of disabling the promoted root uncertainty penalty at 600 and 1,000 visits per move.

The challenger disables the penalty, so a negative estimate favors the promoted search. Both budgets use the same opening pairs.

| Visits | Pairs | W/D/L | nElo (95% CI) |
|---|---:|---:|---:|
| 600 | 350 | 249/199/252 | -1.9 (-27.7, +23.9) |
| 1,000 | 350 | 220/226/254 | -22.1 (-47.9, +3.7) |
