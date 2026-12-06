# Reduce the root uncertainty penalty with the square-policy checkpoint

Test whether the checkpoint trained to predict move origins and destinations benefits from a smaller uncertainty penalty at move selection.

Compared a penalty of 0.7 against 1.0 with a cap of 550 pairs.

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| Gainer | 550 | 345/405/350 | -2.9 (-23.4, +17.7) | Inconclusive |

Kept the incumbent search.
