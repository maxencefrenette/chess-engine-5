# Weight training losses by game length

Test whether weighting every training target by the inverse square root of game length helps under whole-game accounting.

Seed `1537660011413424336`.

| Arm | Positions | Budget (min) | Held-out loss |
|---|---:|---:|---:|
| Control | 955,549 | 60.0 | 2.404887 |
| Treatment | 955,549 | 60.0 | 2.406615 |

| Test | Pairs | W/D/L | nElo (95% CI) | Result |
|---|---:|---:|---:|---|
| Candidate | 6,088 | 4242/3844/4090 | +7.2 (-1.9, +16.8) | Failed |

Normalized weights within each source. The longest quarter of games contributed about 34% of the weight, down from 44%. The gainer failed after 6,088 pairs, so we kept equal weight per position.
