# Second refresh at FFN width 128

Test whether the [18-epoch successor](../2026.11.30-14-narrow-refresh/README.md) can refresh itself. It generated 1,389,547 positions in 10,000 games at 1,000 visits per move.

| Candidate | Self-play positions | Budget (s) | Policy loss | WDL loss | Total loss |
|---|---:|---:|---:|---:|---:|
| Successor | 901,400 | 3594 | 1.76267 | 0.52000 | 2.28267 |

| Test | Pairs | Candidate visits | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---:|---|
| Non-regression [−15, 0] | 891 | 800 | 729/351/702 | +3.4 (-13.8, +20.1) | Passed |

The 128-wide recipe passed two consecutive refresh checks. In a separate time-matched gainer, the **first** narrow successor lost to the incumbent 256-wide model. It received 882 visits against 800, scored 104/68/158 over 165 pairs and failed at −64.9 nElo (95% CI −103.5 to −26.3).
