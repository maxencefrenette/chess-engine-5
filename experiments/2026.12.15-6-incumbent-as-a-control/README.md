# Is the incumbent a useful control?

Check whether playing both recipes against the strongest checkpoint recovers the result of a direct comparison.

The incumbent beat [all five replicas of its own recipe](../2026.12.14-1-training-seed-variance/) and all ten ablations. For each seed, we subtracted the ablation’s nElo against the incumbent from the full model’s nElo against it.

| Objective | Direct nElo (95% CI) | Difference against incumbent (95% CI) |
|---|---:|---:|
| [Next-position WDL](../2026.12.15-2-replicate-afterstate-wdl/) | +46.3 (+27.1, +65.5) | +27.3 (+1.3, +53.4) |
| [Square prediction](../2026.12.15-3-replicate-square-policy/) | +24.2 (+9.6, +38.9) | +1.1 (−23.4, +25.7) |

The indirect comparison took twice as many games per seed and missed the square-prediction gain. Its t intervals describe the five seed differences on one shared opening panel. Opponents and score variance differ across matches, so subtracting two nElo estimates need not recover the direct result.

## Ablations against the incumbent

Each match used the same 500 opening pairs and visit counts as the full models’ matches.

| Seed | Without next WDL, W/D/L | nElo (95% CI) | Without square prediction, W/D/L | nElo (95% CI) |
|---|---|---|---|---|
| 20261204 | 283/289/428 | −65.0 (−86.5, −43.4) | 308/297/395 | −37.5 (−59.1, −15.9) |
| 20261205 | 286/287/427 | −63.2 (−84.7, −41.6) | 276/289/435 | −71.2 (−92.7, −49.6) |
| 20261206 | 303/307/390 | −37.6 (−59.1, −16.0) | 322/303/375 | −23.0 (−44.5, −1.4) |
| 20261207 | 253/283/464 | −94.0 (−115.6, −72.5) | 283/278/439 | −68.5 (−90.1, −47.0) |
| 20261208 | 227/264/509 | −125.8 (−147.3, −104.2) | 312/251/437 | −54.2 (−75.8, −32.7) |

## Same recipe, different seeds

We paired adjacent baseline seeds for two more fixed 500-pair matches. Only the training seed differed within each match.

| Training seeds | W/D/L | nElo (95% CI) |
|---|---|---|
| 20261204 vs 20261205 | 350/286/364 | −5.9 (−27.5, +15.6) |
| 20261206 vs 20261207 | 367/309/324 | +18.5 (−3.0, +40.1) |

Both intervals include zero. These two checks illustrate variation between checkpoints. The [simulation](../2026.12.15-1-checkpoint-vs-recipe-confidence/) estimates how often such variation produces a false recipe gain.

All 32 new matches in this study used the same inference architecture. We retried speed checks before seven matches, keeping the same openings. No games were discarded.
