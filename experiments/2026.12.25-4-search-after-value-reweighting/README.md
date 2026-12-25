# Retune exploration for the lighter WDL objective

Test whether the changed value head supervision shifts the balance between exploration and policy guidance.

Screening seed `7677768160638695249`.

![Screening results](sweep.svg)

Tested `narrow` in confirmation with fresh seed `1028663900048152449`.

| Test | Pairs | W/D/L | nElo (95% CI) | Result |
|---|---:|---:|---:|---|
| focused | 240 | 116/192/172 | -52.2 (-83.4, -21.1) | Fixed |
| wider | 240 | 147/179/154 | -6.8 (-38.0, +24.3) | Fixed |
| sharper | 240 | 136/194/150 | -14.4 (-45.6, +16.7) | Fixed |
| deeper | 240 | 151/184/145 | +6.0 (-25.2, +37.1) | Fixed |
| narrow | 240 | 164/178/138 | +24.5 (-6.6, +55.6) | Fixed |
| moderate | 240 | 161/171/148 | +12.1 (-19.1, +43.2) | Fixed |
| Confirmation | 901 | 577/727/498 | +18.4 (+1.2, +35.0) | Passed |

The first four settings favored lower exploration, so I added `moderate` and `narrow`. Promoted `narrow` after its gainer passed. It uses temperature 2, exploration 0.65, root exploration 1.05 and first-play reduction 0.13.
