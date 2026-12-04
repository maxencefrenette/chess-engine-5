# Replicate the refresh on a new training seed

Measure the effect of the new self-play corpus at matched training settings on a seed chosen before training.

Trained on 597,500 positions per source for 18 epochs with seed 20261203. The weighted budgets were 61.7 minutes on incumbent data and 60.7 on fresh data.

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| Fresh data against incumbent data | 1,000 | 748/563/689 | +12.6 (-2.6, +27.9) | Fixed |

On 40,000 held-out positions per corpus, each model fit its own corpus better.

| Held-out positions | Incumbent-data model, total loss | Fresh-data model, total loss |
|---|---:|---:|
| Incumbent corpus | 2.37918 | 2.40074 |
| Fresh corpus | 2.38156 | 2.35752 |

The most common first move, e4, accounted for 97–98% of games in both corpora. Six-ply opening diversity increased on refresh: effective lines rose from 17 to 70 at 400 visits and from 18 to 39 at 800 visits (inverse probability of two sampled lines matching). The original negative match did not replicate on the new training seed. This comparison includes both the change of teacher and the new self-play sample.
