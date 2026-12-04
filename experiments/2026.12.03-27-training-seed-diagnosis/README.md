# Check checkpoint and search sensitivity to the training seed

Measure how a new training seed affects the incumbent recipe and whether the two promoted search changes transfer to its checkpoint.

Used the incumbent-data checkpoint from the refresh diagnosis (seed 20261203) and the seed-42 incumbent. Each comparison was prespecified at 1,000 pairs.

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| New training seed against seed 42 | 1,000 | 696/557/747 | -11.1 (-26.3, +4.1) | Fixed |
| Promoted search against starting search on the new seed | 1,000 | 714/614/672 | +9.6 (-5.6, +24.9) | Fixed |

The seed changes initialization, position selection, minibatch order and the held-out games. On the 94 games held out by both runs (13,524 positions), total loss was 2.39413 for seed 42 and 2.39377 for the new seed. Neither match resolved a difference from zero at 95%.
