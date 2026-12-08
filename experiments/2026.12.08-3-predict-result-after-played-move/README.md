# Predict the searched WDL after the played move

Train the reply representation to predict the opponent’s next root WDL as well as its policy, using only selected adjacent positions.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| weight-0.1 | 969,600 | 62.1 | 2.41608 |
| weight-0.35 | 969,600 | 62.2 | 2.41434 |

The match resumed at pair 1,001 with the original openings seed and a 2,000-pair cap.

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| weight-0.35 | 1,090 | 797/677/706 | +16.0 (+0.2, +31.2) | Passed |

Promoted the auxiliary WDL objective at weight 0.35.
