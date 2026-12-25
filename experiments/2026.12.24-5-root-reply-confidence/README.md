# Retune reply depth and move eligibility

Test whether deeper replies or a different tradeoff between eligibility and uncertainty improves root move selection.

Screening seed `6751040887037969086`.

![Screening results](sweep.svg)

Tested `wide` in confirmation with fresh seed `1196905158933858426`.

| Test | Pairs | W/D/L | nElo (95% CI) | Result |
|---|---:|---:|---:|---|
| strict | 300 | 182/227/191 | -8.0 (-35.8, +19.8) | Fixed |
| wide | 300 | 193/236/171 | +22.5 (-5.3, +50.3) | Fixed |
| three | 300 | 182/236/182 | +0.0 (-27.8, +27.8) | Fixed |
| four | 300 | 199/209/192 | +5.6 (-22.2, +33.5) | Fixed |
| Confirmation | 3,538 | 2156/2813/2107 | +6.3 (-3.2, +16.8) | Failed |

The two-ply rule with a 5% visit threshold led the screen but failed the gainer SPRT. Kept the current rule.
