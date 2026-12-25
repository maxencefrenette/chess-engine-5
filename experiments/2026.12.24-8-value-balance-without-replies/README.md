# Retune WDL loss after removing the reply policy

Test whether the WDL head needs less weight when it no longer competes with a second policy objective.

Screening seed `1406614360517605945`.

![Screening results](sweep.svg)

Tested 0.25 in confirmation with fresh seed `7657695524854914734`.

| WDL weight | Pairs | W/D/L | nElo (95% CI) | Result |
|---|---:|---:|---:|---|
| 0.40 | 320 | 278/194/168 | +77.3 (+50.3, +104.2) | Fixed |
| 0.85 | 320 | 162/169/309 | -99.0 (-126.0, -72.1) | Fixed |
| 1.20 | 320 | 147/148/345 | -135.4 (-162.3, -108.4) | Fixed |
| 0.25 | 320 | 279/207/154 | +87.4 (+60.4, +114.3) | Fixed |
| 0.15 | 320 | 292/183/165 | +84.2 (+57.3, +111.2) | Fixed |
| 0.25 (confirmation) | 2,656 | 1849/1759/1704 | +9.7 (-1.6, +20.0) | Passed |

Promoted 0.25 over 0.6 after passing the gainer SPRT. The two lightest weights were added after 0.4 led the first screen. The independent estimate was much smaller and its 95% interval includes zero.
