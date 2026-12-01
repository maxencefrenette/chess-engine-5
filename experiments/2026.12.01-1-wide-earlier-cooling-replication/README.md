# Refresh the earlier-cooling successor

Check whether the [ply-25 cooling recipe](../2026.11.30-16-wide-earlier-cooling/README.md) passes non-regression for a second consecutive generation. The promoted checkpoint generated the training games and played against its successor.

Generated 1,715,644 positions at 800 visits per move and trained for 18 epochs.

| Candidate | Self-play positions | Budget (s) | Policy loss | WDL loss | Total loss |
|---|---:|---:|---:|---:|---:|
| Successor | 1,023,100 | 3586 | 1.78071 | 0.55559 | 2.33630 |

| Test | Pairs | Candidate visits | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---:|---|
| Non-regression [−15, 0] | 453 | 800 | 375/198/333 | +16.4 (-7.0, +39.6) | Passed |
