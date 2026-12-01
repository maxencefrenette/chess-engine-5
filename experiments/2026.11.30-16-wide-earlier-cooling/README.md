# Earlier cooling in wide-model self-play

Test whether cooling self-play at ply 25 instead of 45 helps the stronger 800-visit checkpoint train its own successor.

Generated 1,735,777 positions at 800 visits per move and trained for 18 epochs.

| Candidate | Self-play positions | Budget (s) | Policy loss | WDL loss | Total loss |
|---|---:|---:|---:|---:|---:|
| Successor | 1,049,300 | 3610 | 1.76787 | 0.59487 | 2.36273 |

| Test | Pairs | Candidate visits | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---:|---|
| Non-regression [−15, 0] | 440 | 800 | 360/204/316 | +17.7 (-6.2, +41.4) | Passed |

The checkpoint also beat the previous playing baseline in a matched-speed [0, 15] gainer over 500 pairs, scoring 478/195/327 and **+61.1 nElo** (95% CI +39.5 to +82.6). Promoted it for both play and self-play after [its own refresh passed non-regression](../2026.12.01-1-wide-earlier-cooling-replication/README.md).
