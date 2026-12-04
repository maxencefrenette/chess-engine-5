# Apply the uncertainty penalty to reply selection

Test whether the opponent’s best searched reply should also be selected with the promoted root uncertainty penalty.

Use the same penalty coefficient as at the root. After selecting the reply, back up its unpenalized value.

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| Gainer | 1,918 | 1326/1191/1319 | +3.6 (-8.1, +16.3) | Failed |

Kept the penalty at the root.
