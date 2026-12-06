# Supervise square probabilities in the playing policy

Test whether training the playing policy on its summed origin and destination probabilities improves strength beyond the existing auxiliary head.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| marginal-weight-0.2 | 919,600 | 59.7 | 2.44023 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| marginal-weight-0.2 | 445 | 281/288/321 | -17.0 (-40.4, +6.7) | Failed |

Kept the incumbent.
