# Spend fewer positions on near-certain results

Test whether sampling fewer boards with a searched WDL probability of at least 98% makes the self-play budget more useful.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| keep-0.25 | 837,600 | 59.0 | 2.43669 |
| keep-0.5 | 837,600 | 59.5 | 2.42779 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| keep-0.5 | 275 | 170/164/216 | -34.1 (-63.8, -4.2) | Failed |

Kept the incumbent.
