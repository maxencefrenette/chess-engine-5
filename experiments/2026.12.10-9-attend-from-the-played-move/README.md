# Attend to the board from the played move

Let the recorded move’s source and destination select the squares used by the training-only reply policy and WDL decoder.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| Incumbent | 858,400 | 59.7 | 2.38876 |
| move query | 846,000 | 60.9 | 2.38807 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| move query | 2,381 | 1662/1571/1529 | +10.2 (-1.6, +20.9) | Passed |

Promoted the candidate. The query starts at uniform attention and adds 8,192 training-only weights. Both playing checkpoints contain 147,251 parameters.

At the same position count and batch size, median training time was 101.4 µs per position with mean pooling and 105.7 µs with move attention (4 short runs each, alternating order).
