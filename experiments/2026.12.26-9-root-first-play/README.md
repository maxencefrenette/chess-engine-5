# First-play reduction at the root

Test whether unvisited moves at the root need a different starting value from those deeper in the tree.

Screening seed `6434982464199168884`. Tested `0.30` on fresh seed `9109881161906186155`.

The highest reduction in the first screen, 0.30, led the field. Adding 0.40 and 0.55 left it in first place.

![First-play reduction at the root](sweep.svg)

| Test | Pairs | W/D/L | nElo (95% CI) | Result |
|---|---:|---:|---:|---|
| 0.0 | 240 | 154/179/147 | +7.8 (-23.4, +38.9) | Fixed |
| 0.06 | 240 | 164/173/143 | +24.3 (-6.8, +55.5) | Fixed |
| 0.20 | 240 | 150/176/154 | -4.7 (-35.9, +26.4) | Fixed |
| 0.30 | 240 | 163/188/129 | +39.6 (+8.5, +70.8) | Fixed |
| 0.40 | 240 | 151/174/155 | -4.3 (-35.5, +26.8) | Fixed |
| 0.55 | 240 | 146/192/142 | +4.6 (-26.6, +35.7) | Fixed |
| Confirmation | 1,037 | 710/726/638 | +16.6 (+0.4, +32.2) | Passed |

Promoted 0.30 at the root. The initial value for an unvisited move is the parent’s mean score minus the reduction, floored at −1. The rest of the tree keeps 0.13 and self-play keeps 0.15.
