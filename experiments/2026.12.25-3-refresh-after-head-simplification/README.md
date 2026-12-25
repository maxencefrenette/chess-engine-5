# Refresh self-play after simplifying the training heads

Generate new 400- and 800-visit games with the promoted checkpoint and test its successor against it.

Seed `1055983655245405529`.

Generated 3,214,928 positions in 20,600 games. Training used 934,882 positions from 5,933 whole games and spent 61.0 minutes of budget.

| Test | Pairs | W/D/L | nElo (95% CI) | Result |
|---|---:|---:|---:|---|
| Candidate | 214 | 119/138/171 | -52.3 (-86.1, -18.4) | Failed |

Failed the data-refresh SPRT. Kept the incumbent checkpoint and original training pools.
