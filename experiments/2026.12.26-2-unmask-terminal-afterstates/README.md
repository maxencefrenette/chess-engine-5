# Use every played move for WDL supervision

Remove the mask on each game’s last move by using the exact outcome from the next player’s perspective when there is no next search.

Seed `9042914081368553258`.

| Arm | Positions | Budget (min) | Held-out loss |
|---|---:|---:|---:|
| Control | 955,583 | 60.0 | 2.401138 |
| Treatment | 955,583 | 59.7 | 2.399004 |

| Test | Pairs | W/D/L | nElo (95% CI) | Result |
|---|---:|---:|---:|---|
| Candidate | 242 | 199/134/151 | +40.0 (+8.2, +71.5) | Passed |

This supplied 6,398 extra labels, including 4,814 checkmates and 1,584 draws. Passed non-regression and promoted the simpler recipe. The short match leaves substantial uncertainty about the gain.
