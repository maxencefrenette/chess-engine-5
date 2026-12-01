# Second 800-visit refresh at FFN width 256

Test whether the [18-epoch successor](../2026.11.30-12-fresh-data-800-visits/README.md) can refresh itself. It generated 1,660,203 positions in 12,500 games at 800 visits per move.

| Candidate | Self-play positions | Budget (s) | Policy loss | WDL loss | Total loss |
|---|---:|---:|---:|---:|---:|
| Successor | 999,000 | 3608 | 1.74127 | 0.50711 | 2.24838 |

| Test | Pairs | Candidate visits | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---:|---|
| Non-regression [−15, 0] | 2,168 | 800 | 1688/817/1831 | -10.7 (-21.9, +1.5) | Failed |
