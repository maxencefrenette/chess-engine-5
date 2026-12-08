# Remove losing visits from endgame policy targets

Test whether preserving search’s relative preferences among result-preserving moves improves policy supervision on reached tablebase positions.

Corrected positions with up to five pieces, a fresh halfmove clock and a single recorded occurrence. Held-out policies and all WDL targets retained their original values.

| Source | Eligible rows | Policies changed | Visit mass discarded on eligible rows |
|---|---:|---:|---:|
| 400 visits | 15,737 | 3,284 | 1.41% |
| 800 visits | 13,882 | 3,270 | 1.05% |

The run used 958,600 positions and 59.3 budget minutes.

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| Filtered policy | 916 | 594/620/618 | -3.3 (-19.9, +13.9) | Failed |

Kept the incumbent.
