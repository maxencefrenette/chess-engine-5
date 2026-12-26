# Select a root move without examining replies

Test whether choosing the visit leader or ranking the root’s children directly can replace the two-ply negamax blend.

Screening seed `6248190481009053299`.

![Screening results](sweep.svg)

Tested `one-ply` with fresh seed `193458950194918743`.

| Test | Pairs | W/D/L | nElo (95% CI) | Result |
|---|---:|---:|---:|---|
| visits | 260 | 133/175/212 | -74.5 (-104.4, -44.6) | Fixed |
| one-ply | 260 | 181/185/154 | +25.4 (-4.5, +55.3) | Fixed |
| all-visited | 260 | 179/178/163 | +14.7 (-15.2, +44.6) | Fixed |
| conservative | 260 | 162/190/168 | -5.8 (-35.7, +24.1) | Fixed |
| light | 260 | 166/200/154 | +12.4 (-17.5, +42.3) | Fixed |
| Confirmation | 1,212 | 784/768/872 | -15.1 (-29.6, +0.2) | Failed |

The strongest screen used the existing visit threshold and uncertainty penalty at depth one. It failed non-regression on fresh openings. Kept two plies.
