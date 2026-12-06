# Retune the peak learning rate on book self-play

Test whether the gated network benefits from changing peak learning rate with the interleaved book data.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| lr-0.0021 | 1,027,600 | 61.3 | 2.42057 |
| lr-0.00364 | 1,027,600 | 61.2 | 2.43159 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| lr-0.0021 | 2,301 | 1606/1414/1582 | +4.7 (-6.2, +16.5) | Failed |

Kept the incumbent.
