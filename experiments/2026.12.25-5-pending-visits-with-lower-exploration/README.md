# Pending visits under lower exploration

Compare half a virtual loss and the branch mean against a full virtual loss with the newly tuned search.

Screening seed `7546311853085668423`.

![Screening results](sweep.svg)

Started confirmation of `half` with fresh seed `6364428390078539646`.

| Test | Pairs | W/D/L | nElo (95% CI) | Result |
|---|---:|---:|---:|---|
| half | 180 | 109/148/103 | +8.4 (-27.6, +44.4) | Fixed |
| mean | 180 | 86/137/137 | -67.7 (-103.6, -31.7) | Fixed |

Stopped the confirmation at the time limit before an SPRT verdict. The last reported 900 pairs scored 553/711/536 W/D/L and +5.0 nElo (95% CI −11.0 to +21.1). Kept full virtual loss.
