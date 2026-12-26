# Buy more shallow games while keeping training exposure equal

Test whether a 2:1 mix of 400-visit and 800-visit positions improves playing strength when each deeper position gets twice as many training passes.

Both arms used seed `7912801302566080600` and the same held-out games.

| Arm | 400-visit positions × epochs | 800-visit positions × epochs | Examples seen | Budget (min) | 800-visit held-out loss |
|---|---:|---:|---:|---:|---:|
| Control | 477,855 × 20 | 477,722 × 20 | 19,111,540 | 60.1 | 2.405873 |
| Treatment | 675,528 × 15 | 337,964 × 30 | 20,271,840 | 60.0 | 2.402739 |

| Test | Pairs | W/D/L | nElo (95% CI) | Result |
|---|---:|---:|---:|---|
| Gainer | 500 | 414/312/274 | +60.4 (+38.8, +81.9) | Passed |

Promoted the 2:1 mix. It fit 57,915 extra positions into the budget and kept training exposure within 0.1% of an even split. Held-out loss fell by 0.0031 on 800-visit games and 0.0008 on a separate check of all 1,110 held-out 400-visit games. The match interval covers this pair of checkpoints from one training seed.
