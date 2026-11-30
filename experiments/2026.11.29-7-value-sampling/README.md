# Value sample rate

Test how the density of game-result and root-WDL supervision affects playing strength.

All candidates were evaluated on the same 156,468 held-out positions.

| Value sample rate | Unique positions | Budget (s) | Policy loss | WDL loss | Total loss |
|---:|---:|---:|---:|---:|---:|
| 0.75 | 994,000 | 3591 | 1.64021 | 0.64993 | 2.29014 |
| 0.5 | 994,000 | 3590 | 1.63966 | 0.64959 | 2.28924 |
| 1 | 994,000 | 3593 | 1.63967 | 0.64874 | 2.28841 |

![Held-out loss by value sample rate](loss.svg)

The [0, 15] nElo gainer for **value sample rate 1** on seed 2950 **passed** after 1,487 pairs. Candidate W/D/L 1187/712/1075, nElo +13.1 (-0.8, +26.2), 95% CI.

Promoted value sample rate 1.
