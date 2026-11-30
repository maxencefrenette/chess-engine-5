# Feed-forward widths above 256

Test whether widths 384 and 512 improve on the [promoted 256-wide feed-forward layer](../2026.11.30-4-feed-forward-width/README.md) at time-matched visits.

| Feed-forward width | Positions | Budget (s) | Policy loss | WDL loss | Total loss |
|---:|---:|---:|---:|---:|---:|
| 256 | 994,000 | 3603 | 1.63366 | 0.64706 | 2.28072 |
| 384 | 994,000 | 3633 | 1.63085 | 0.64602 | 2.27687 |
| 512 | 994,000 | 3676 | 1.63582 | 0.64708 | 2.28289 |

Fixed gauntlet on 450 shared opening pairs (seed 3160).

| Feed-forward width | Candidate visits | W/D/L | nElo (95% CI) |
|---:|---:|---:|---:|
| 384 | 732 | 338/191/371 | -14.4 (-37.1, +8.3) |
| 512 | 680 | 328/197/375 | -20.6 (-43.4, +2.1) |

![Playing strength by feed-forward width](nelo.svg)

Kept 256.
