# Share pawn structure with neighboring files

Give each square a learned contribution from each adjacent file’s pawn pattern to represent passed pawns, pawn chains, and isolated pawns.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| Adjacent files | 827,200 | 60.1 | 2.39527 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| Adjacent files | 273 | 154/194/198 | -34.6 (-64.5, -4.5) | Failed |

Kept the incumbent.
