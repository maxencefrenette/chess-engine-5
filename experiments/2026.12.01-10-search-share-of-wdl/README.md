# Share of WDL supervision from search

Test how much of the WDL target should come from the smoothed search prediction. The rest comes from the game outcome.

| Search fraction | Self-play positions | Budget (s) | Policy loss | WDL loss | Total loss |
|---|---:|---:|---:|---:|---:|
| 0.5 (baseline) | 1,023,100 | 3609 | 1.77875 | 0.55527 | 2.33402 |
| 0.3 | 1,023,100 | 3599 | 1.78168 | 0.55153 | 2.33321 |
| 0.7 | 1,023,100 | 3595 | 1.79507 | 0.56047 | 2.35554 |

Each held-out WDL loss uses its own target mixture.

Fixed gauntlet on 420 shared opening pairs.

| Search fraction | Visits | W/D/L | nElo (95% CI) |
|---|---:|---:|---:|
| 0.3 | 800 | 292/210/338 | -22.5 (-46.1, +1.0) |
| 0.7 | 800 | 287/151/402 | -52.4 (-75.9, -28.9) |

Both fractions scored below the baseline in the gauntlet. Kept 0.5.
