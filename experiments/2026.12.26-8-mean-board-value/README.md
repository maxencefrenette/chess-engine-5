# Mean pooling for the main value head

Test whether a plain average over the 64 squares can replace the main WDL head’s attention query.

Shared training seed `299985250636480499`.

Mean pooling cut training time per example by 3.2% and inference time per batch by 3.5%. The candidate used 621–1,036 visits per move against 600–1,000.

| Arm | Positions | Budget (min) | Policy loss | WDL loss | Total loss |
|---|---:|---:|---:|---:|---:|
| Control | 1,013,249 | 60.0 | 1.84004 | 0.59058 | 2.43062 |
| Candidate | 1,027,988 | 59.8 | 1.83409 | 0.59018 | 2.42427 |

| Test | Pairs | W/D/L | nElo (95% CI) | Result |
|---|---:|---:|---:|---|
| Non-regression | 475 | 304/270/376 | -30.8 (-53.6, -7.6) | Failed |

Kept attention. Mean pooling improved held-out loss but failed non-regression.
