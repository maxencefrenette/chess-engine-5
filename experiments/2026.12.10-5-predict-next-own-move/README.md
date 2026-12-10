# Predict the destination on the next own turn

Adapt multi-token prediction to chess by forecasting destination probabilities two plies ahead, using only already-paid sequences of three positions.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| Incumbent | 847,400 | 58.9 | 2.40654 |
| weight-0.04 | 852,800 | 60.7 | 2.40554 |
| weight-0.12 | 852,800 | 60.5 | 2.40843 |

The initial speed check measured a 0.17% difference. Reversing checkpoint order over 31 paired benchmark blocks gave a candidate/baseline time ratio of 1.00006 and passed the matched-speed check. The table uses a fresh opening seed and excludes games started by an earlier calibration executable.

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| weight-0.04 | 336 | 203/224/245 | -25.7 (-52.5, +1.3) | Failed |

Kept the incumbent.
