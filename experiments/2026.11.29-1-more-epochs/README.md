# Epochs

Test whether more epochs over fewer unique positions improve the model within one hour.

All candidates were evaluated on the same 156,468 held-out positions.

| Epochs | Unique positions | Budget (s) | Policy loss | WDL loss | Total loss |
|---:|---:|---:|---:|---:|---:|
| 18 | 994,000 | 3596 | 1.64181 | 0.64903 | 2.29084 |
| 21 | 951,000 | 3592 | 1.64108 | 0.64974 | 2.29083 |
| 24 | 910,000 | 3595 | 1.63852 | 0.64859 | 2.28711 |

![Held-out loss by epochs](loss.svg)

The [0, 15] nElo gainer for **epochs 24** on seed 2901 **failed** after 664 pairs. Candidate W/D/L 497/298/533, nElo -8.2 (-27.5, +11.5), 95% CI.

Kept the incumbent.
