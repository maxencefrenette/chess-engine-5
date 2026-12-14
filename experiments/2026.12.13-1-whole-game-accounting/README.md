# Charge self-play by whole game

Measure the strength cost of charging for every position in each training game.

After holding out games, sample whole games in random order until each source reaches 454,000 positions. Train on every position, including the rest of the final game.

| Sampling | Training games | Positions trained on | Generation cost under whole-game accounting | Held-out loss |
|---|---:|---:|---:|---:|
| Weighted positions | 18,540 | 833,200 | 99m51s | 2.39128 |
| Whole games | 6,074 | 908,202 | 33m09s | 2.39254 |

The previous budget charged 30m25s for the selected positions. The new baseline spent 60m06s including 26m57s of training and evaluation.

| Fixed match | W/D/L | nElo (95% CI) |
|---|---|---|
| 1,000 pairs against the previous baseline | 629/629/742 | −24.9 (−40.2, −9.7) |

Adopted the whole-game checkpoint as the baseline for the revised budget.
