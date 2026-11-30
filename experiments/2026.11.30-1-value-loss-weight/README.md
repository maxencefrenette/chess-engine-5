# Value loss weight

Tune the weight of value supervision with all selected positions supplying WDL targets.

| Value loss weight | Positions | Budget (s) | Policy loss | WDL loss | Total loss |
|---:|---:|---:|---:|---:|---:|
| 0.4 | 994,000 | 3595 | 1.63869 | 0.64990 | 2.28858 |
| 0.6 | 994,000 | 3593 | 1.63967 | 0.64874 | 2.28841 |
| 0.85 | 994,000 | 3592 | 1.64176 | 0.64791 | 2.28967 |
| 1.2 | 994,000 | 3583 | 1.64883 | 0.64761 | 2.29643 |

Fixed gauntlet on 500 shared opening pairs (seed 3030).

| Value loss weight | Candidate visits | W/D/L | nElo (95% CI) |
|---:|---:|---:|---:|
| 0.4 | 800 | 351/223/426 | -30.6 (-52.2, -9.1) |
| 0.85 | 800 | 395/227/378 | +6.6 (-14.9, +28.2) |
| 1.2 | 800 | 428/202/370 | +23.5 (+1.9, +45.1) |

![Playing strength by value loss weight](nelo.svg)

The [0, 15] nElo gainer for **1.2** on seed 3031 **failed** after 1,444 pairs. Candidate W/D/L 1148/586/1154, nElo +1.6 (-11.7, +15.7), 95% CI.

Kept 0.6.
