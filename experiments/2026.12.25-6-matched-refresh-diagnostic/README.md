# Compare the refresh and original self-play pools across matched seeds

Check whether the [refresh loss](../2026.12.25-3-refresh-after-head-simplification/) persists when both checkpoints are trained from scratch with the same seed.

**The refresh averaged −2.7 nElo (95% CI −44.3, +38.8).** The large loss against the incumbent did not repeat consistently. The interval still includes regressions larger than 15 nElo, so keep the current training pools.

| Shared training seed | Refresh W/D/L | nElo (95% CI) |
|---|---:|---:|
| 3283465519671450586 | 655/596/749 | −20.1 (−35.3, −4.9) |
| 190871513006832244 | 654/686/660 | −1.3 (−16.6, +13.9) |
| 2552470640322229961 | 723/617/660 | +13.3 (−2.0, +28.5) |

Only the dataset paths changed between arms. All six runs targeted 940,702 positions over 20 epochs and spent 59.3–60.9 minutes each. Each match used 1,000 fixed game pairs, independent opening seeds and equal visits. The table uses pentanomial intervals. The headline uses a two-sided t interval across the three seed estimates.

The pools differ in teacher and self-play seed. These matches measure the difference between these two pools. They cannot isolate incumbent selection bias or tell us how much results vary across new generations.
