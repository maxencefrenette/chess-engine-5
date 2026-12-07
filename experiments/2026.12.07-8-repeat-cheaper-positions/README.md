# Give cheaper positions more training passes

Train on the same positions with 30 epochs for 400-visit data and 18 epochs for 800-visit data. The baseline uses 24 epochs for each.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| 30/18 epochs | 996,000 | 60.1 | 2.43642 |

The gainer was capped at 1,393 pairs for the overnight deadline.

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| 30/18 epochs | 367 | 225/241/268 | -22.7 (-48.3, +3.2) | Failed |

Kept the incumbent.
