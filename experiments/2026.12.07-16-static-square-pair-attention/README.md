# Replace dynamic attention biases with learned square-pair priors

Test whether four static square-pair bias maps can retain Smolgen’s spatial knowledge while allowing more visits at matched inference time.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| static-bias | 1,049,200 | 58.8 | 2.44647 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| static-bias | 184 | 111/96/161 | -57.7 (-94.3, -20.9) | Failed |

Kept the incumbent.
