# Retune exploration after removing pawn embeddings

Test whether adjusting policy temperature, exploration and first-play reduction improves search on the new checkpoint.

Screening seed `283197479531963605`.

![Screening results](sweep.svg)

Confirmed `root-only` with fresh seed `7839426536607973`.

| Test | Pairs | W/D/L | nElo (95% CI) | Result |
|---|---:|---:|---:|---|
| narrow | 280 | 154/225/181 | -23.0 (-51.9, +5.8) | Fixed |
| deep | 280 | 166/223/171 | -4.2 (-33.0, +24.6) | Fixed |
| soft | 280 | 169/209/182 | -11.5 (-40.3, +17.3) | Fixed |
| sharp | 280 | 183/188/189 | -5.1 (-33.9, +23.7) | Fixed |
| broad-root | 280 | 184/199/177 | +5.9 (-22.9, +34.7) | Fixed |
| wide-root | 280 | 174/202/184 | -8.0 (-36.9, +20.8) | Fixed |
| root-only | 280 | 192/191/177 | +13.2 (-15.6, +42.0) | Fixed |
| cautious | 280 | 168/207/185 | -14.0 (-42.8, +14.9) | Fixed |
| Confirmation | 886 | 615/619/538 | +18.5 (+1.2, +35.2) | Passed |

The initial screen favored wider root exploration, so I added three settings to isolate it. Raising root exploration alone from 1.05 to 1.4 passed the gainer SPRT. Promoted 1.4.
