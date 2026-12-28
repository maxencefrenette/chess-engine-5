# Direct WDL prediction after attention pooling

Test whether a linear projection can replace the 16-unit hidden layer and ReLU in the WDL head.

Shared training seed `521519187634265213`.

| Arm | Positions | Budget (min) | Policy loss | WDL loss | Total loss |
|---|---:|---:|---:|---:|---:|
| Control | 1,023,038 | 59.3 | 1.82534 | 0.66453 | 2.48987 |
| Candidate | 1,023,038 | 59.0 | 1.82902 | 0.66553 | 2.49456 |

| Test | Pairs | W/D/L | nElo (95% CI) | Result |
|---|---:|---:|---:|---|
| Non-regression | 1,035 | 642/695/733 | -16.9 (-32.7, -0.6) | Failed |

Kept the hidden layer. The direct projection increased both held-out losses and failed non-regression.
