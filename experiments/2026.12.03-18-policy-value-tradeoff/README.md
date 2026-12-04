# Retune the WDL loss weight

Test whether the mixed-depth recipe benefits from a different balance between policy and WDL supervision.

| Candidate | Positions | Budget (min) | Policy loss | WDL loss | Total loss |
|---|---:|---:|---:|---:|---:|
| Incumbent | 1,195,000 | 61.4 | 1.79968 | 0.55961 | 2.35929 |
| wdl-weight-0.45 | 1,195,000 | 61.3 | 1.80225 | 0.56056 | 2.36280 |
| wdl-weight-0.8 | 1,195,000 | 61.3 | 1.80152 | 0.55935 | 2.36087 |

| Candidate | Pairs | W/D/L | nElo (95% CI) |
|---|---:|---:|---:|
| wdl-weight-0.45 | 300 | 194/190/216 | -15.6 (-43.5, +12.2) |
| wdl-weight-0.8 | 300 | 211/175/214 | -2.1 (-29.9, +25.8) |

Kept the incumbent recipe.
