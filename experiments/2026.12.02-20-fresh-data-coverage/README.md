# Use more fresh positions and fewer epochs

Test whether spending more of the budget on distinct positions lets the failed refresh produce a stronger model.

The 18-epoch control and both candidates learned from the same fresh 400/800-visit games. Each candidate spent the shorter training time on additional positions, equally divided between the two sources.

| Candidate | Positions | Budget (min) | Policy loss | WDL loss | Total loss |
|---|---:|---:|---:|---:|---:|
| 18 epochs | 1,171,600 | 60.2 | 1.77831 | 0.56016 | 2.33847 |
| 8 epochs | 1,461,600 | 59.3 | 1.78170 | 0.56139 | 2.34309 |
| 12 epochs | 1,330,000 | 59.3 | 1.78023 | 0.56146 | 2.34169 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| 12 epochs against incumbent | 142 | 74/80/130 | -80.8 (-123.2, -38.3) | Failed |

Kept the incumbent.
