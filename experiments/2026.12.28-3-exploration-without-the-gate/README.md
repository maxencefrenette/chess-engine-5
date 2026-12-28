# Exploration with the gate-free model

Test whether less or more exploration below the root improves on 0.65 after removing the channel gate.

Screening seed `6985037159682382343`.

![Exploration with the gate-free model](sweep.svg)

| Test | Pairs | W/D/L | nElo (95% CI) | Result |
|---|---:|---:|---:|---|
| 0.50 | 170 | 108/130/102 | +8.0 (-29.1, +45.0) | Fixed |
| 0.80 | 170 | 101/127/112 | -15.0 (-52.1, +22.0) | Fixed |

0.50 led the screen, but both intervals include zero. There was no time for a fresh confirmation before the cutoff, so 0.65 stays in use.
