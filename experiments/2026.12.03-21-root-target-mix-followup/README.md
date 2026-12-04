# Retune how much search supervises WDL

Test whether the mixed-depth recipe benefits from changing the share of the value target supplied by search.

Each mixture also changes the held-out WDL target. The gauntlet compares playing strength.

| Candidate | Positions | Budget (min) | Policy loss | WDL loss | Total loss |
|---|---:|---:|---:|---:|---:|
| Incumbent | 1,195,000 | 61.4 | 1.79968 | 0.55961 | 2.35929 |
| search-0.35 | 1,195,000 | 61.5 | 1.80513 | 0.56298 | 2.36811 |
| search-0.65 | 1,195,000 | 61.2 | 1.80336 | 0.55696 | 2.36033 |

| Candidate | Pairs | W/D/L | nElo (95% CI) |
|---|---:|---:|---:|
| search-0.35 | 300 | 216/163/221 | -3.3 (-31.1, +24.5) |
| search-0.65 | 300 | 214/170/216 | -1.5 (-29.3, +26.4) |

Both candidates scored close to even in the gauntlet. Kept the 50% search / 50% game-result target.
