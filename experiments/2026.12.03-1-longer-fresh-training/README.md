# Spend more of the refresh budget on training

Test whether training longer on fewer unique positions can produce a stronger successor from the fresh self-play games.

The three models trained on positions selected from the same 20,600 games. Each source contributed half the selected positions.

| Candidate | Positions | Budget (min) | Policy loss | WDL loss | Total loss |
|---|---:|---:|---:|---:|---:|
| 18 epochs | 1,171,600 | 60.2 | 1.77831 | 0.56016 | 2.33847 |
| 24 epochs | 1,047,200 | 61.0 | 1.77984 | 0.55966 | 2.33950 |
| 32 epochs | 917,000 | 62.9 | 1.78070 | 0.55950 | 2.34020 |

![Held-out loss over the five epoch settings on the fresh dataset](loss.svg)

| Candidate | Pairs | W/D/L | nElo (95% CI) |
|---|---:|---:|---:|
| 24 epochs | 300 | 228/140/232 | -2.7 (-30.5, +25.2) |
| 32 epochs | 300 | 218/151/231 | -9.2 (-37.0, +18.7) |

Kept the incumbent.
