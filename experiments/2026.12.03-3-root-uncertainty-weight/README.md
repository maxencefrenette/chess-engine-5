# Tune the root uncertainty penalty

Test whether giving the promoted root uncertainty penalty more weight improves move selection.

| Candidate | Pairs | W/D/L | nElo (95% CI) |
|---|---:|---:|---:|
| 1.5 | 350 | 238/212/250 | -9.9 (-35.7, +15.9) |
| 2.0 | 350 | 244/218/238 | +4.7 (-21.1, +30.5) |
| 3.0 | 350 | 243/219/238 | +3.4 (-22.3, +29.2) |

![Playing strength by root uncertainty penalty](nelo.svg)

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| 2.0 | 391 | 255/238/289 | -20.8 (-45.8, +4.4) | Failed |

Kept the incumbent search.
