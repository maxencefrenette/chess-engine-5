# Refresh self-play with legal move counts

Test whether the new model improves the training data it generates.

Shared training seed `2180514937407479862`.

The deployed model generated 13,733 games at 400 visits and 6,867 at 800 visits. Trained the control on the previous data and the candidate on the fresh data. The losses use different held-out games.

| Arm | Positions | Budget (min) | Policy loss | WDL loss | Total loss |
|---|---:|---:|---:|---:|---:|
| Control | 1,023,084 | 58.9 | 1.81376 | 0.69208 | 2.50585 |
| Candidate | 1,038,443 | 60.8 | 1.82016 | 0.65238 | 2.47254 |

| Test | Pairs | W/D/L | nElo (95% CI) | Result |
|---|---:|---:|---:|---|
| Refresh | 1,478 | 1037/953/966 | +8.1 (-5.8, +21.3) | Passed |

Passed the [−5, +10] nElo refresh SPRT. Promoted the new data and checkpoint.
