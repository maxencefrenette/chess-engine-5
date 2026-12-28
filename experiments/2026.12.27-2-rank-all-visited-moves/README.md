# Rank every visited move

Test whether an uncertainty penalty alone can replace the rule excluding moves with fewer than 15% of the local visit leader’s visits.

Screening seed `4222652541055063657`. Tested `2.1` on fresh seed `4600150118574593187`.

Rows show the number of estimated standard errors subtracted at the root. The two highest penalties were added after 1.7 led the first screen.

![Rank every visited move](sweep.svg)

| Test | Pairs | W/D/L | nElo (95% CI) | Result |
|---|---:|---:|---:|---|
| 0.75 | 260 | 162/191/167 | -5.2 (-35.1, +24.7) | Fixed |
| 1.0 | 260 | 160/199/161 | -1.6 (-31.6, +28.3) | Fixed |
| 1.3 | 260 | 162/189/169 | -8.1 (-38.0, +21.9) | Fixed |
| 1.7 | 260 | 171/193/156 | +15.8 (-14.2, +45.7) | Fixed |
| 2.1 | 260 | 174/201/145 | +30.1 (+0.2, +60.0) | Fixed |
| 2.6 | 260 | 163/209/148 | +15.8 (-14.1, +45.8) | Fixed |
| Confirmation | 2,356 | 1467/1757/1488 | -4.7 (-16.5, +6.1) | Passed |

The 2.1 penalty passed non-regression. Removed the visit cutoff at both plies. The confirmation estimate was slightly negative, so this counts as a simplification.
