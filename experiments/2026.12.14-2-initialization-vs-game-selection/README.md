# Initialization versus training game selection

Measure how much playing strength varies with initial weights, selected self-play games, and their interaction.

**The incumbent initialization was unusually strong on its own game sample.** Switching to the two other initializations changed strength by an average of −107.4 nElo (95% CI −124.3, −91.5) on that sample and −0.5 nElo (−19.4, +18.2) on the other two samples. The difference was +106.9 nElo (+80.7, +133.3).

After subtracting estimated match noise, the interaction accounted for **54%** of strength variance across these nine combinations, initialization **24%**, and game selection **22%**. With only three seeds per factor, these shares describe this grid. For recipe comparisons, pair candidates and controls on both seeds and repeat across combinations.

## Fixed matches against the incumbent

Seeds omit the prefix `202612`. All nine runs used the same 950 held-out games and batch-shuffle seed (03). Each sample drew whole games from the same pool, with about 32% overlap between samples. Changing samples also changed which examples appeared in each batch.

| Initialization | Games | Held-out loss | W/D/L | nElo (95% CI) |
|---|---|---:|---|---|
| 03 | 03 | 2.3925 | — | Reference |
| 03 | 09 | 2.3970 | 285/309/406 | −52.2 (−73.7, −30.6) |
| 03 | 10 | 2.3954 | 321/313/366 | −20.3 (−41.8, +1.3) |
| 09 | 03 | 2.4019 | 253/258/489 | −100.1 (−121.7, −78.6) |
| 09 | 09 | 2.3964 | 319/265/416 | −40.7 (−62.3, −19.2) |
| 09 | 10 | 2.3993 | 305/294/401 | −41.6 (−63.2, −20.1) |
| 10 | 03 | 2.4003 | 234/273/493 | −114.8 (−136.3, −93.2) |
| 10 | 09 | 2.3954 | 338/272/390 | −23.0 (−44.6, −1.5) |
| 10 | 10 | 2.3975 | 301/305/394 | −41.6 (−63.1, −20.0) |

The control reproduced the incumbent weights byte for byte. Each other checkpoint played the same 500 opening pairs at equal visits. Three inference speed checks were retried before the affected matches. No games were discarded.

We split variance into row means, column means and residuals. Jointly resampling opening pairs 25,000 times gave the match noise in each component and the 95% intervals for the contrasts above. These intervals cover match uncertainty for the chosen checkpoints.
