# Use constant root exploration

Test whether a fixed root exploration constant can replace scaling by legal move count.

Screening seed `497303566061232304`.

![Screening results](sweep.svg)

Tested 1.15 in confirmation with fresh seed `5783697323147261816`.

| Root exploration | Pairs | W/D/L | nElo (95% CI) | Result |
|---|---:|---:|---:|---|
| 1.15 | 300 | 207/203/190 | +14.7 (-13.2, +42.5) | Fixed |
| 1.4 | 300 | 177/230/193 | -13.0 (-40.9, +14.8) | Fixed |
| 1.65 | 300 | 183/213/204 | -17.9 (-45.7, +10.0) | Fixed |
| 0.9 | 300 | 172/209/219 | -35.2 (-63.0, -7.3) | Fixed |
| 1.15 (confirmation) | 1,931 | 1210/1432/1220 | -3.7 (-16.3, +8.1) | Passed |

Promoted 1.15 after it passed non-regression. Using 0.9 at every node gave the weakest screen result.
