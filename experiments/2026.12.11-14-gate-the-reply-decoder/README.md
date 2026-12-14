# Gate the shared reply decoder

Use a SiLU-gated hidden layer to combine move and board features in the auxiliary reply policy and value decoder.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| Gated | 833,200 | 59.9 | 2.39172 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| Gated | 278 | 164/183/209 | -33.8 (-63.4, -4.0) | Failed |

Kept the incumbent.
