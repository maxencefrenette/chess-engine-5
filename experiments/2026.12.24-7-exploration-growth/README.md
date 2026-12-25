# Vary how exploration grows with visits

Replace the square root of parent visits by powers 0.3, 0.4, 0.6 and 0.7, matching the old scale at 16 internal and 512 root visits.

Screening seed `4057441766350452534`.

![Screening results](sweep.svg)

| Exponent | Pairs | W/D/L | nElo (95% CI) | Result |
|---|---:|---:|---:|---|
| 0.3 | 250 | 144/192/164 | -18.2 (-48.7, +12.3) | Fixed |
| 0.4 | 250 | 153/196/151 | +1.9 (-28.7, +32.4) | Fixed |
| 0.6 | 250 | 138/216/146 | -8.4 (-38.9, +22.1) | Fixed |
| 0.7 | 250 | 139/192/169 | -28.9 (-59.4, +1.6) | Fixed |

Kept the square root. The best screen result was close to zero and both extremes scored worse, so I skipped confirmation.
