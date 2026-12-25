# Tune first-play reduction alongside the policy prior

Test whether changing policy temperature, internal exploration and first-play reduction together improves search.

Screening seed `3068208835532815420`.

![Screening results](sweep.svg)

Tested `soft` in confirmation with fresh seed `744495963575801878`.

| Test | Pairs | W/D/L | nElo (95% CI) | Result |
|---|---:|---:|---:|---|
| sharp | 250 | 129/177/194 | -58.5 (-89.0, -28.0) | Fixed |
| soft | 250 | 176/184/140 | +33.3 (+2.7, +63.8) | Fixed |
| optimistic | 250 | 128/199/173 | -45.6 (-76.1, -15.1) | Fixed |
| cautious | 250 | 154/195/151 | +2.8 (-27.7, +33.3) | Fixed |
| Confirmation | 733 | 488/563/415 | +21.4 (+2.6, +39.8) | Passed |

Promoted `soft` after it passed the gainer SPRT. It raises policy temperature from 2 to 2.35 and first-play reduction from 0.15 to 0.20 while reducing internal exploration from 1 to 0.9.
