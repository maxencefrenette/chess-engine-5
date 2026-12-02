# Blend later search values into the WDL target

Test whether search values from later positions along the played line improve value supervision. Working backward within each game, blend the current root WDL with the next selected position’s smoothed WDL from the current player’s perspective. The future value gets weight `decay^ply_gap`.

At decay 0.6, the mean absolute change in the search score was 0.020 across paid training positions and 0.036 in the first 25 plies.

| Candidate | Self-play positions | Budget (s) | Policy loss | WDL loss | Total loss |
|---|---:|---:|---:|---:|---:|
| Baseline | 1,023,100 | 3586 | 1.78071 | 0.55559 | 2.33630 |
| 0.6 | 1,023,100 | 3609 | 1.77875 | 0.55527 | 2.33402 |
| 0.9 | 1,023,100 | 3606 | 1.78104 | 0.55478 | 2.33582 |

Each WDL loss uses the corresponding smoothed target. Selection used playing strength.

Fixed gauntlet on 400 shared opening pairs.

| Candidate | Visits | W/D/L | nElo (95% CI) |
|---|---:|---:|---:|
| 0.6 | 800 | 323/182/295 | +13.9 (-10.2, +38.0) |
| 0.9 | 800 | 318/185/297 | +10.9 (-13.2, +35.0) |

| Test | Pairs | Candidate visits | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---:|---|
| Gainer · 0.6 | 500 | 800 | 441/214/345 | +40.6 (+19.0, +62.1) | Passed |

Promoted 0.6.
