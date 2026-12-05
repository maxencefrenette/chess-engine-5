# Keep one shuffle per training round

Test whether reshuffling the mixed examples each round can replace repeated shuffles within each source.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| round-shuffle | 1,056,200 | 60.3 | 2.41853 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| round-shuffle | 708 | 476/383/557 | -21.9 (-40.5, -2.8) | Failed |

Kept the incumbent.
