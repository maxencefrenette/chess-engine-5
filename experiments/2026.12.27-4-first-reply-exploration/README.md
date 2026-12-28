# Exploration on the opponent’s first reply

Test whether the opponent’s first reply benefits from a different exploration constant than deeper nodes.

Screening seed `4676235779686207034`.

![Exploration on the opponent’s first reply](sweep.svg)

| Test | Pairs | W/D/L | nElo (95% CI) | Result |
|---|---:|---:|---:|---|
| 0.30 | 280 | 162/199/199 | -31.3 (-60.1, -2.4) | Fixed |
| 0.48 | 280 | 167/218/175 | -7.7 (-36.5, +21.1) | Fixed |
| 0.90 | 280 | 165/227/168 | -2.6 (-31.4, +26.2) | Fixed |
| 1.40 | 280 | 170/204/186 | -13.3 (-42.1, +15.6) | Fixed |

Every variant scored below the control. Kept 0.65 below the root and skipped confirmation.
