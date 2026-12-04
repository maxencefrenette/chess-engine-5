# Set the WDL target mix by search depth

Test whether 400- and 800-visit games should use different weights on search WDL and the final game result.

The settings give the fraction of the WDL target supplied by search for 400 / 800 visits. Each arm uses the incumbent’s positions and epochs. Held-out WDL targets change with the mixture.

| Search share, 400 / 800 | Positions | Budget (min) |
|---|---:|---:|
| 0.25 / 0.75 | 1,195,000 | 61.5 |
| 0.75 / 0.25 | 1,195,000 | 62.0 |

| Candidate | Pairs | W/D/L | nElo (95% CI) |
|---|---:|---:|---:|
| 0.25 / 0.75 | 350 | 239/205/256 | -10.5 (-36.2, +15.3) |
| 0.75 / 0.25 | 350 | 217/198/285 | -41.7 (-67.5, -15.9) |

Kept the shared WDL target mix.
