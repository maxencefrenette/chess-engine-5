# Change the search-value smoothing horizon

Test whether shorter or longer smoothing of future search values helps the mixed-depth recipe.

Changing the decay also changes the held-out WDL targets. The match gauntlet selected the candidate.

| Candidate | Positions | Budget (min) | Policy loss | WDL loss | Total loss |
|---|---:|---:|---:|---:|---:|
| Incumbent | 1,195,000 | 61.4 | 1.79968 | 0.55961 | 2.35929 |
| decay-0.45 | 1,195,000 | 61.4 | 1.80416 | 0.55989 | 2.36404 |
| decay-0.75 | 1,195,000 | 61.4 | 1.80426 | 0.55967 | 2.36393 |

| Candidate | Pairs | W/D/L | nElo (95% CI) |
|---|---:|---:|---:|
| decay-0.45 | 300 | 214/175/211 | +2.1 (-25.8, +29.9) |
| decay-0.75 | 300 | 208/177/215 | -5.0 (-32.9, +22.8) |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| decay-0.45 | 518 | 354/289/393 | -13.5 (-35.3, +8.7) | Failed |

Kept the incumbent recipe.
