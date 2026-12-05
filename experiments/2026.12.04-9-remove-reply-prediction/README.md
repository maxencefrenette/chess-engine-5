# Remove prediction of the opponent’s reply

Test whether the training-only reply policy can be removed and its cost reinvested in more positions.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| no-reply | 1,077,600 | 58.9 | 2.41091 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| no-reply | 1,877 | 1278/1074/1402 | -11.5 (-23.4, +1.3) | Failed |

Kept the incumbent.
