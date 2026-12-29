# Can the search tell when it needs more time?

Measure how often the chosen move changes as the search deepens, grouped by the share of root visits it received early on.

Replayed 1,835 CE5 turns from 40 random games in the [Stockfish reference match](../2026.12.28-4-stockfish-benchmark/README.md), up to 50 turns per game, with batch 32. Approximated a 3+0.03 move budget using 30% of the recorded time at 77,000 visits/s. Compared the move at one quarter of that budget with the move at twice the budget.

| Visit share at ¼ budget | Positions | Move changed | Change rate |
|---|---:|---:|---:|
| Below 25% | 519 | 270 | 52.0% |
| 25% to <50% | 419 | 162 | 38.7% |
| 50% to <75% | 301 | 65 | 21.6% |
| 75% or more | 596 | 17 | 2.9% |

The most stable group accounted for 35% of the nominal visit budget. Test shifting some of its time to less settled positions in timed games. Agreement with a deeper search alone cannot establish playing strength.
