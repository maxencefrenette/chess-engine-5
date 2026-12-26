# Wider root exploration on the 2:1 training mix

Test whether raising root exploration above 1.4 improves play with the [2:1 training mix](../2026.12.26-4-more-shallow-games-equal-exposure/).

Screening seed `1105431247031268641`.

![Screening results](sweep.svg)

Tested the screening leader, `1.7`, with fresh seed `3440095947154685116`.

| Test | Pairs | W/D/L | nElo (95% CI) | Result |
|---|---:|---:|---:|---|
| 1.7 | 190 | 140/115/125 | +19.4 (-15.6, +54.4) | Fixed |
| 2.0 | 190 | 127/140/113 | +17.0 (-18.0, +52.0) | Fixed |
| 2.4 | 190 | 128/128/124 | +4.6 (-30.4, +39.7) | Fixed |
| Confirmation | 760 | 482/549/489 | -2.0 (-19.6, +15.7) | Interrupted |

The gainer had no verdict at the time limit. The confirmation row shows the last logged pairs. Kept root exploration at 1.4.
