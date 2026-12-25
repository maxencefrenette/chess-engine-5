# Replace the uncertainty penalty with a visit threshold

Test whether admitting only moves with a larger fraction of the leader’s visits can replace the root uncertainty penalty.

Screening seed `3100454122985289207`.

![Screening results](sweep.svg)

| Test | Pairs | W/D/L | nElo (95% CI) | Result |
|---|---:|---:|---:|---|
| quarter | 250 | 124/201/175 | -49.1 (-79.6, -18.6) | Fixed |
| half | 250 | 126/194/180 | -51.6 (-82.1, -21.1) | Fixed |
| three-quarters | 250 | 104/198/198 | -94.9 (-125.5, -64.4) | Fixed |

Kept the uncertainty penalty. All three 95% intervals fell below the non-regression lower bound, so I skipped confirmation.
