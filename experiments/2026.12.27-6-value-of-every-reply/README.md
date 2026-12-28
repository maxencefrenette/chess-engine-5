# Weight of the strongest reply

Retune how much the strongest searched reply contributes to the root move score now that all visited moves are eligible.

Screening seed `3537795075242808524`. Tested `1.00` on fresh seed `1122825490251509145`.

![Weight of the strongest reply](sweep.svg)

| Test | Pairs | W/D/L | nElo (95% CI) | Result |
|---|---:|---:|---:|---|
| 0.25 | 320 | 191/240/209 | -16.3 (-43.3, +10.6) | Fixed |
| 0.45 | 320 | 191/260/189 | +2.4 (-24.6, +29.3) | Fixed |
| 0.60 | 320 | 190/262/188 | +3.7 (-23.2, +30.7) | Fixed |
| 0.85 | 320 | 182/255/203 | -27.8 (-54.8, -0.8) | Fixed |
| 1.00 | 320 | 202/257/181 | +22.8 (-4.1, +49.8) | Fixed |
| Confirmation | 961 | 582/744/596 | -2.4 (-18.5, +14.2) | Failed |

The full reply weight led screening but failed the gainer on fresh openings. Kept 0.70.
