# Position block size

Sample short runs of plies within each game so more paid positions can also supply opponent replies. Shuffle the selected rows for training.

| Plies per block | Positions | Reply targets | Budget (s) | Policy loss | WDL loss | Total loss |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 994,000 | 681,206 | 3593 | 1.63967 | 0.64874 | 2.28841 |
| 2 | 994,000 | 834,016 | 3594 | 1.64006 | 0.64845 | 2.28852 |
| 4 | 994,000 | 910,542 | 3603 | 1.63919 | 0.64924 | 2.28844 |

![Held-out total loss by position block size](loss.svg)

The [0, 15] nElo gainer for **4** on seed 3041 **failed** after 179 pairs. Candidate W/D/L 115/74/169, nElo -59.0 (-96.0, -21.8), 95% CI.

Kept 1.
