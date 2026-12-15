# Training seed variance

Estimate how much the baseline recipe's playing strength varies across training seeds.

Five replicas trained on the same self-play pool for 60.0–60.6 budget minutes each. The seed changed the game split, selected games, initialization and batch order together. Each played the incumbent (seed 20261203) on the same 500 opening pairs with equal visits per pair.

| Training seed | W/D/L | nElo (95% CI) |
|---|---|---|
| 20261204 | 290/319/391 | −46.4 (−67.9, −24.8) |
| 20261205 | 308/305/387 | −34.8 (−56.4, −13.3) |
| 20261206 | 304/329/367 | −27.6 (−49.2, −6.1) |
| 20261207 | 262/303/435 | −77.1 (−98.7, −55.6) |
| 20261208 | 279/297/424 | −62.8 (−84.4, −41.3) |

The observed standard deviation was 20.3 nElo. Subtracting the estimated match variance (11.2 nElo standard deviation) in quadrature gives **16.9 nElo of training standard deviation** (approximate 95% CI 4.8–57.0).

We resampled the 500 opening pairs jointly across replicas 25,000 times to estimate match noise. The interval comes from simulating independent, normally distributed training effects on top of that noise. Five replicas leave considerable uncertainty about the magnitude.

All five lost to the incumbent. To compare recipes, train both recipes on the same prespecified seeds. No checkpoint was promoted.
