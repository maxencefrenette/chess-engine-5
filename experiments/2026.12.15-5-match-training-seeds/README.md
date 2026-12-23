# Match training seeds

Measure how much pairing training seeds reduces the spread of a recipe comparison.

We repeated the ten direct matches using the same checkpoints, openings and visit budgets. Each model now faced the ablation from the next seed, wrapping around at the end.

| Objective | Same-seed SD (nElo) | Rotated SD (nElo) |
|---|---:|---:|
| [Next-position WDL](../2026.12.15-2-replicate-afterstate-wdl/) | 15.5 | 39.4 |
| [Square prediction](../2026.12.15-3-replicate-square-policy/) | 11.8 | 29.1 |

Both objectives scored positively on all five matched seeds and lost one match under rotation. The observed SD was about 2.5 times larger under rotation. These are descriptive comparisons on the same five seeds. The rotated matches share seeds across rows and supply no independent confirmation.

## Rotated opponents

Each row uses 500 fixed pairs per objective. Seeds omit the prefix `202612`. Results are from the perspective of the model with the objective enabled.

| Seeds | WDL head W/D/L | nElo (95% CI) | Square head W/D/L | nElo (95% CI) |
|---|---|---|---|---|
| 04 vs 05 | 416/299/285 | +57.0 (+35.4, +78.5) | 423/284/293 | +57.6 (+36.1, +79.2) |
| 05 vs 06 | 359/304/337 | +9.4 (−12.2, +31.0) | 396/292/312 | +36.9 (+15.3, +58.4) |
| 06 vs 07 | 462/270/268 | +83.2 (+61.6, +104.7) | 373/284/343 | +12.7 (−8.9, +34.2) |
| 07 vs 08 | 455/252/293 | +68.3 (+46.7, +89.8) | 384/274/342 | +17.8 (−3.8, +39.3) |
| 08 vs 04 | 349/281/370 | −8.4 (−30.0, +13.1) | 344/265/391 | −20.5 (−42.0, +1.1) |

## Check all 120 pairings

Using the [shared opponent](../2026.12.15-6-incumbent-as-a-control/), we could also pair every full model’s score with every ablation’s score. Matching seeds gave the fifth-lowest SD of the 120 assignments for next-position WDL (21.0 versus median 39.7 nElo) and the 23rd-lowest for square prediction (19.8 versus median 28.6 nElo).
