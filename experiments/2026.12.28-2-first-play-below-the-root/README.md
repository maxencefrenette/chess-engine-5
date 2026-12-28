# First-play reduction below the root

Test whether unvisited moves deeper in the search need a different initial value with the gate-free model.

Screening seed `4115060252303782123`. Tested `0.17` on fresh seed `8020320948166101981`.

![First-play reduction below the root](sweep.svg)

| Test | Pairs | W/D/L | nElo (95% CI) | Result |
|---|---:|---:|---:|---|
| 0.06 | 220 | 110/167/163 | -57.6 (-90.1, -25.1) | Fixed |
| 0.10 | 220 | 123/179/138 | -16.0 (-48.5, +16.6) | Fixed |
| 0.17 | 220 | 149/174/117 | +36.6 (+4.1, +69.2) | Fixed |
| 0.23 | 220 | 110/157/173 | -65.9 (-98.4, -33.3) | Fixed |
| Confirmation | 1,401 | 852/1092/858 | +1.4 (-12.0, +15.7) | Failed |

The 0.17 reduction led screening but failed confirmation. Kept 0.13 below the root and 0.30 at the root.
