# Final learning-rate ratio

Test a lower final learning rate with the higher peak rate.

| Final learning-rate ratio | Positions | Budget (s) | Policy loss | WDL loss | Total loss |
|---:|---:|---:|---:|---:|---:|
| 0 | 994,000 | 3603 | 1.62773 | 0.64583 | 2.27356 |
| 0.04 | 994,000 | 3599 | 1.62923 | 0.64634 | 2.27557 |
| 0.1 | 994,000 | 3603 | 1.63366 | 0.64706 | 2.28072 |

![Held-out total loss by final learning-rate ratio](loss.svg)

The [0, 15] nElo gainer for **0.0** on seed 3071 **failed** after 1,534 pairs. Candidate W/D/L 1187/692/1189, nElo +2.2 (-10.8, +15.9), 95% CI.

Kept 0.1.
