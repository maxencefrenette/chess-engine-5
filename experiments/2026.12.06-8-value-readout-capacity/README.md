# Increase the hidden width of the WDL head

Test whether a larger WDL readout improves playing strength at matched inference time.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| width-32 | 995,200 | 60.3 | 2.43664 |
| width-64 | 995,200 | 60.2 | 2.43657 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| width-64 | 418 | 268/258/310 | -18.6 (-42.6, +5.7) | Failed |

The two widths finished within 0.0001 held-out loss, so the smaller head also received a fixed-length screen.

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| width-32 | 200 | 133/117/150 | -17.1 (-51.2, +17.1) | Fixed |

Kept the incumbent.
