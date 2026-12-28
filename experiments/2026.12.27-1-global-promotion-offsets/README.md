# Shared promotion scores

Test whether five learned offsets can replace the projection that scores pawn promotions from each destination square.

Shared training seed `8665935463936311543`.

| Arm | Positions | Budget (min) | Policy loss | WDL loss | Total loss |
|---|---:|---:|---:|---:|---:|
| Control | 1,022,956 | 59.6 | 1.80865 | 0.68457 | 2.49322 |
| Candidate | 1,022,956 | 59.3 | 1.80786 | 0.68395 | 2.49181 |

| Test | Pairs | W/D/L | nElo (95% CI) | Result |
|---|---:|---:|---:|---|
| Non-regression | 463 | 335/294/297 | +15.9 (-7.3, +38.8) | Passed |

Passed non-regression and promoted the simpler head. One offset covers ordinary moves and one covers each promotion piece. This removes the 128-weight projection and the separate promotion mask.
