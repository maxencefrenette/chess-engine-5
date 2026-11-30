# Feed-forward width

Test whether a wider feed-forward layer buys enough playing strength to offset its inference cost.

| Feed-forward width | Positions | Budget (s) | Policy loss | WDL loss | Total loss |
|---:|---:|---:|---:|---:|---:|
| 128 | 994,000 | 3593 | 1.63967 | 0.64874 | 2.28841 |
| 192 | 994,000 | 3599 | 1.63682 | 0.64759 | 2.28441 |
| 256 | 994,000 | 3603 | 1.63366 | 0.64706 | 2.28072 |

Fixed gauntlet on 500 shared opening pairs (seed 3060).

| Feed-forward width | Candidate visits | W/D/L | nElo (95% CI) |
|---:|---:|---:|---:|
| 192 | 765 | 410/219/371 | +16.1 (-5.4, +37.7) |
| 256 | 725 | 421/211/368 | +21.3 (-0.2, +42.9) |

![Playing strength by feed-forward width](nelo.svg)

The [0, 15] nElo gainer for **256** on seed 3061 **passed** after 727 pairs. Candidate W/D/L 611/318/525, nElo +21.5 (+2.6, +39.9), 95% CI. Candidate visits 725 against 800.

Promoted feed-forward width 256.

The promoted teacher generated 69,181 positions in 204.8 seconds over 500 self-play games at 1,000 visits (seed 30142). At 2.96 ms of generation per position and the measured training speed, an 18-epoch refresh would fit roughly 903,000 unique training positions in 60 minutes.
