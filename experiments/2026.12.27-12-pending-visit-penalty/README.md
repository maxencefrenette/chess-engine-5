# A fixed penalty for pending visits

Test whether penalizing each outstanding evaluation relative to the move’s observed mean improves search.

Screening seed `2349603399470932303`. Tested `0.35` on fresh seed `2739427473316974216`.

During selection the candidate used `Q − penalty × pending / (completed + pending)`. Completed visits alone determined Q.

![A fixed penalty for pending visits](sweep.svg)

| Test | Pairs | W/D/L | nElo (95% CI) | Result |
|---|---:|---:|---:|---|
| 0.35 | 270 | 171/214/155 | +14.7 (-14.7, +44.1) | Fixed |
| 0.65 | 270 | 153/224/163 | -10.1 (-39.5, +19.2) | Fixed |
| 1.00 | 270 | 173/201/166 | +6.7 (-22.6, +36.1) | Fixed |
| 1.40 | 270 | 169/212/159 | +9.8 (-19.6, +39.1) | Fixed |
| 0.20 | 270 | 166/215/159 | +6.6 (-22.8, +35.9) | Fixed |
| 1.80 | 270 | 152/229/159 | -7.5 (-36.9, +21.9) | Fixed |
| Confirmation | 1,074 | 638/857/653 | -1.2 (-16.5, +14.7) | Failed |

The 0.35 penalty led screening and failed the gainer. Kept full virtual loss.
