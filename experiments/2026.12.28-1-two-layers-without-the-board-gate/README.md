# Remove the board-wide channel gate

Test whether a two-layer model can drop the affine gate that scales and shifts every square using the board mean.

Shared training seed `1186910040178392318`.

The gate-free benchmark took 3.9% less time per training example and 6.9% less per inference batch. The first match used 645–1,075 candidate visits against 600–1,000. The successor trained on fresh self-play and played at equal visits.

| Arm | Positions | Budget (min) | Policy loss | WDL loss | Total loss |
|---|---:|---:|---:|---:|---:|
| Control | 1,187,610 | 60.1 | 1.82498 | 0.64906 | 2.47404 |
| Candidate | 1,210,953 | 59.9 | 1.83446 | 0.65037 | 2.48483 |
| Successor | 1,250,201 | 60.5 | 1.83481 | 0.64342 | 2.47823 |

| Test | Pairs | W/D/L | nElo (95% CI) | Result |
|---|---:|---:|---:|---|
| Non-regression | 2,150 | 1392/1498/1410 | -4.3 (-16.5, +6.9) | Passed |
| Successor vs candidate | 670 | 455/461/424 | +7.7 (-11.8, +26.8) | Passed |

Both non-regression tests passed. Removed the gate and promoted the candidate. The successor supplies the new dataset and training budget.
