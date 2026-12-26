# Push the shallow-to-deep mix to 4:1

Test whether moving further toward 400-visit games improves on the [2:1 recipe](../2026.12.26-4-more-shallow-games-equal-exposure/) while keeping training exposure evenly split.

Both arms used seed `2177593261416378262` and the same held-out games.

| Arm | 400-visit positions × epochs | 800-visit positions × epochs | Examples seen | Budget (min) | 800-visit held-out loss |
|---|---:|---:|---:|---:|---:|
| Control | 675,636 × 15 | 337,725 × 30 | 20,266,290 | 60.2 | 2.391416 |
| Treatment | 850,345 × 12.5 | 212,686 × 50 | 21,263,656 | 59.9 | 2.400514 |

| Test | Pairs | W/D/L | nElo (95% CI) | Result |
|---|---:|---:|---:|---|
| Gainer | 148 | 79/83/134 | -77.1 (-118.6, -35.5) | Failed |

Kept 2:1. The 4:1 mix added 49,670 positions overall, but held-out loss rose by 0.0073 on 400-visit games and 0.0091 on 800-visit games. Its loss fell by 0.0210 on a random sample of 32,768 shared 800-visit training positions, suggesting overfitting after 50 passes over the smaller deep dataset.
