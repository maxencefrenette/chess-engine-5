# Exploration in playing search

Compare exploration with the incumbent setting of 1.4 at 800 visits per move on 1,000 shared opening pairs (seed 2910).

| Exploration | W/D/L | nElo (95% CI) |
|---:|---:|---:|
| 1.0 | 826/498/676 | +31.7 (+16.4, +46.9) |
| 1.2 | 798/485/717 | +16.9 (+1.7, +32.2) |
| 1.6 | 697/504/799 | -21.6 (-36.8, -6.4) |
| 1.8 | 658/466/876 | -45.3 (-60.6, -30.1) |

![Playing strength by exploration](nelo.svg)

The [0, 15] nElo gainer for **1.0** on seed 2911 **passed** after 500 pairs. Candidate W/D/L 414/261/325, nElo +35.8 (+14.3, +57.4), 95% CI.

Promoted 1.0 for playing search.
