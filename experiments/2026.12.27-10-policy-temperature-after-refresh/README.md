# Policy temperature after the refresh

Test whether the refreshed model benefits from sharper or softer move priors in search.

Screening seed `8458917946855124624`. Tested `1.60` on fresh seed `9085675025610137800`.

![Policy temperature after the refresh](sweep.svg)

| Test | Pairs | W/D/L | nElo (95% CI) | Result |
|---|---:|---:|---:|---|
| 1.60 | 280 | 175/218/167 | +7.1 (-21.7, +35.9) | Fixed |
| 1.80 | 280 | 175/210/175 | +0.0 (-28.8, +28.8) | Fixed |
| 2.20 | 280 | 169/204/187 | -15.7 (-44.5, +13.1) | Fixed |
| 2.50 | 280 | 175/199/186 | -9.0 (-37.8, +19.9) | Fixed |
| 1.30 | 280 | 156/229/175 | -16.4 (-45.2, +12.4) | Fixed |
| 1.45 | 280 | 171/221/168 | +2.9 (-26.0, +31.7) | Fixed |
| Confirmation | 884 | 543/659/566 | -3.6 (-20.4, +13.7) | Failed |

The sharpest setting in the first screen, 1.60, stayed ahead after adding 1.30 and 1.45. It failed the gainer on new openings. Kept 2.00.
