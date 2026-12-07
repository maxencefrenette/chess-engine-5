# Give the channel gate both average and peak square features

Test whether each channel’s strongest square adds useful context to the affine gate’s board average.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| mean-and-max | 985,800 | 60.4 | 2.43942 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| mean-and-max | 154 | 83/93/132 | -71.1 (-111.2, -30.9) | Failed |

Kept the incumbent.
