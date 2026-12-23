# Predict the next position’s WDL across five seeds

Check whether [predicting the next root WDL](../2026.12.08-3-predict-result-after-played-move/) still improves the current recipe under whole-game accounting.

**+46.3 nElo (95% CI +27.1, +65.5).** The objective won on all five seeds. Omitting any single seed still gave a positive lower bound. Held-out total loss fell on all five, by 0.00354 on average.

| Seed | W/D/L with weight 0.35 vs 0 | nElo (95% CI) |
|---|---|---|
| 20261204 | 392/336/272 | +53.9 (+32.3, +75.4) |
| 20261205 | 376/319/305 | +30.6 (+9.0, +52.1) |
| 20261206 | 381/304/315 | +29.7 (+8.1, +51.2) |
| 20261207 | 405/312/283 | +52.9 (+31.3, +74.4) |
| 20261208 | 429/290/281 | +64.6 (+43.0, +86.1) |

Each [baseline replica](../2026.12.14-1-training-seed-variance/) played its same-seed ablation for 500 fixed pairs with equal visits and a separate opening draw per seed. Both sides trained on the same games in the same order. Budgets ranged from 59.2 to 60.5 minutes.

The headline interval uses the five match estimates as observations in a t interval with four degrees of freedom. We planned two directional tests, this one and [square prediction](../2026.12.15-3-replicate-square-policy/), at [2.5% each](https://www.itl.nist.gov/div898/handbook/prc/section4/prc473.htm). This one passed (one-sided p = 0.0013).
