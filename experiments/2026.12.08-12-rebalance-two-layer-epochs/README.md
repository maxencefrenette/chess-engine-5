# Rebalance positions and epochs for the two-layer network

Find how many epochs to spend on each paid position now that the trunk has two attention blocks and the reply head predicts WDL.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| 12 epochs | 1,021,400 | 59.7 | 2.42581 |
| 16 epochs | 919,400 | 59.6 | 2.42332 |
| 20 epochs (incumbent) | 837,600 | 60.1 | 2.42243 |
| 28 epochs | 707,400 | 59.7 | 2.42405 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| 16 epochs | 188 | 104/119/153 | -56.1 (-92.4, -19.7) | Failed |

Kept the incumbent.
