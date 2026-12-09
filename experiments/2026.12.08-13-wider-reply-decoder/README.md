# Widen the training-only reply decoder

Test whether a larger shared hidden layer for reply policy and WDL can teach the playing trunk more effectively.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| width-128 | 828,400 | 59.8 | 2.42857 |
| width-256 | 810,000 | 58.5 | 2.43000 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| width-128 | 1,584 | 1152/973/1043 | +12.6 (-1.0, +25.4) | Passed |

Promoted width 128. The decoder is discarded after training, so both playing networks have 134,563 parameters.
