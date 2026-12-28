# Legal move counts on each square

Test whether explicit mobility helps the model choose moves and evaluate positions.

Shared training seed `3146645452145344638`.

Used a spare input channel for the number of legal departures minus arrivals on each square, divided by four. All legal moves count, including unvisited ones. Inference took 0.6% longer, within the matched-speed tolerance.

| Arm | Positions | Budget (min) | Policy loss | WDL loss | Total loss |
|---|---:|---:|---:|---:|---:|
| Control | 1,023,067 | 59.3 | 1.81754 | 0.66654 | 2.48408 |
| Candidate | 1,023,067 | 59.5 | 1.81911 | 0.66810 | 2.48721 |

| Test | Pairs | W/D/L | nElo (95% CI) | Result |
|---|---:|---:|---:|---|
| Gainer | 1,775 | 1244/1172/1134 | +11.8 (-1.2, +23.9) | Passed |

Promoted the candidate. It passed the gainer despite a 0.0031 increase in held-out loss.
