# Piece-routed experts for training on replies

Select a low-rank reply decoder residual by the piece that played the recorded move, giving training additional capacity at zero inference cost.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| Incumbent | 847,400 | 58.9 | 2.40654 |
| rank-8 | 848,800 | 59.8 | 2.40386 |
| rank-32 | 848,800 | 59.8 | 2.40448 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| rank-8 | 697 | 445/473/476 | -7.0 (-25.8, +12.1) | Failed |

Kept the incumbent.
