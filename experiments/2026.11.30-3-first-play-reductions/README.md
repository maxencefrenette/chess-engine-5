# First-play reduction

Test a larger reduction to the parent value when scoring unvisited moves. The incumbent setting was 0.15.

Fixed gauntlet on 600 shared opening pairs (seed 3050).

| First-play reduction | Candidate visits | W/D/L | nElo (95% CI) |
|---:|---:|---:|---:|
| 0.2 | 800 | 462/294/444 | +6.2 (-13.5, +25.9) |
| 0.28 | 800 | 351/249/600 | -86.5 (-106.2, -66.8) |
| 0.38 | 800 | 254/194/752 | -181.8 (-201.5, -162.1) |

![Playing strength by first-play reduction](nelo.svg)

The [0, 15] nElo gainer for **0.2** on seed 3051 **failed** after 2,009 pairs. Candidate W/D/L 1521/991/1506, nElo +4.0 (-7.5, +16.4), 95% CI.

Kept 0.15.
