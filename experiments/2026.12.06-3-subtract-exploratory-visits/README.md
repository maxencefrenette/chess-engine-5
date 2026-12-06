# Remove exploratory visits from policy targets

Test whether subtracting one visit from each move below the most-visited count improves training targets for the move and square policies.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| one-visit-discount | 996,000 | 60.1 | 2.40086 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| one-visit-discount | 974 | 664/597/687 | -2.6 (-18.8, +14.1) | Failed |

Kept the incumbent.
