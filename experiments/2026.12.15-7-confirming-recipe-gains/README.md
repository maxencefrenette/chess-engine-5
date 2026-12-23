# Confirming a recipe gain

Test how to confirm gains against the baseline recipe without selecting for a lucky checkpoint.

## Proposed rule

1. Screen cheaply with [comparable held-out losses](../2026.12.15-4-holdout-variance/) or a gauntlet, then freeze one candidate. Reserve five fresh seeds for confirmation. Train both recipes with [matching seeds](../2026.12.15-5-match-training-seeds/) on the same self-play pool at 60 minutes each. Use cached controls only if their results played no part in selection.
2. Play 500 fixed game pairs per seed with a fresh opening draw for each match and the usual visit scaling. If the first two results sum to zero or less, stop without promotion. Otherwise finish all five. Decide once, without adding or replacing seeds.
3. Give each match equal weight. Promote if the lower end of the [95% t interval](https://www.itl.nist.gov/div898/handbook/prc/section3/prc311.htm) clears zero. With five nElo estimates that means `mean − 2.776 × sample_sd / √5 > 0`. The spread already includes training and match noise. Do not pool games or add `training_nelo_stddev` again.

For each seed, point the evaluator at the paired control. Omit `--matched-speed` when inference speed changes.

```sh
mise run eval-model -- fixed "$candidate" --set baseline_dir="$control" --set max_pairs=500 --matched-speed
```

Both [next-position WDL](../2026.12.15-2-replicate-afterstate-wdl/) and [square prediction](../2026.12.15-3-replicate-square-policy/) cleared this threshold. These are retrospective tests on one pool. To test data generation, draw fresh self-play per seed for each recipe. Keep [the incumbent](../2026.12.15-6-incumbent-as-a-control/) and SPRT for deployment decisions.

## Cost and sensitivity

With existing self-play, a complete comparison takes about 3h05 with cached controls or 5h21 training both sides. Early rejection uses 3.5 seeds on average for symmetric neutral changes, saving 30% of the work. If the first two sum to zero or less, the largest possible positive t statistic is √6 ≈ 2.45, below 2.776.

We simulated a true +15 nElo gain using [the same game-pair model](../2026.12.15-1-checkpoint-vs-recipe-confidence/). The first three designs have roughly the same estimated cost when training both sides and finishing every match. Each cell gives the fraction of 100,000 trials that passed.

| SD of true differences across seeds | 3 × 2,500 pairs | 4 × 1,250 | 5 × 500 | 10 × 500 |
|---|---:|---:|---:|---:|
| 10 nElo | 27% | 40% | 40% | 81% |
| 24 nElo | 10% | 14% | 17% | 36% |

As a check on match length, we resampled opening pairs within each of the ten direct matches 60,000 times per length. Square prediction cleared the rule in 56% of resamples at 250 pairs, 75% at 500 and 90% at 1,000. This varies only the openings and keeps the trained checkpoints fixed.

**Keep screening results out of confirmation.** In 500,000 simulated sweeps of five neutral candidates against a shared control, we advanced the highest positive result. Counting its screening seed among the five confirmations doubled false gains from 2.5% to 5.1% among finalists. We used independent normal training effects with SD 16.9 nElo and 500-pair match noise.

The t interval assumes independent, approximately normal seed differences. [Rare training failures](../2026.12.15-1-checkpoint-vs-recipe-confidence/) can invalidate it. For a separate consistency check, five wins in five independent trials have probability at most 1/32 if the win probability is at most half. That [sign test](https://itl.nist.gov/div898/software/dataplot/refman1/auxillar/signtest.htm) addresses how often a change wins, regardless of margin.
