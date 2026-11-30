# Peak learning rate

Tune the peak learning rate on the current training recipe.

All candidates were evaluated on the same 156,468 held-out positions.

| Peak learning rate | Unique positions | Budget (s) | Policy loss | WDL loss | Total loss |
|---:|---:|---:|---:|---:|---:|
| 0.002 | 994,000 | 3596 | 1.64181 | 0.64903 | 2.29084 |
| 0.0014 | 994,000 | 3593 | 1.65303 | 0.65005 | 2.30308 |
| 0.0028 | 994,000 | 3591 | 1.64021 | 0.64993 | 2.29014 |

![Held-out loss by peak learning rate](loss.svg)

The [0, 15] nElo gainer for **peak learning rate 0.0028** on seed 2940 **passed** after 2,861 pairs. Candidate W/D/L 2302/1284/2136, nElo +9.4 (-1.7, +19.4), 95% CI.

Promoted peak learning rate 0.0028.
