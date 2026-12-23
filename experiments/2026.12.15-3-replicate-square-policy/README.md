# Predict move origins and destinations across five seeds

Check whether [predicting the source and destination visit distributions](../2026.12.05-3-auxiliary-move-square-policy/) still improves the current recipe under whole-game accounting.

**+24.2 nElo (95% CI +9.6, +38.9).** Three individual match intervals included zero. All five estimates were positive, and the mean stayed significant after omitting any single seed.

| Seed | W/D/L with weight 0.08 vs 0 | nElo (95% CI) |
|---|---|---|
| 20261204 | 374/300/326 | +21.2 (−0.3, +42.8) |
| 20261205 | 390/319/291 | +42.9 (+21.4, +64.5) |
| 20261206 | 391/279/330 | +26.2 (+4.7, +47.8) |
| 20261207 | 381/285/334 | +19.6 (−2.0, +41.1) |
| 20261208 | 366/294/340 | +11.1 (−10.4, +32.7) |

We used the [same five-seed design](../2026.12.15-2-replicate-afterstate-wdl/) with fresh openings and 500 fixed pairs per seed. Budgets ranged from 59.1 to 60.5 minutes. The gain passed the planned one-sided 2.5% threshold (p = 0.0050).

The mean change in held-out total loss was −0.00147 (95% CI −0.00394, +0.00100). Requiring a significant loss reduction would have screened out this gain.
