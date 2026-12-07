# Give deeper positions more training passes

Train on the same positions with 18 epochs for 400-visit data and 30 epochs for 800-visit data. The baseline uses 24 epochs for each.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| 18/30 epochs | 996,000 | 60.2 | 2.44084 |

The gainer was capped at 2,641 pairs for the overnight deadline.

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| 18/30 epochs | 296 | 184/176/232 | -31.2 (-59.9, -2.2) | Failed |

Kept the incumbent.
