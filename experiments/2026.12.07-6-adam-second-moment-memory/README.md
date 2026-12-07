# Shorten AdamW’s second-moment memory

Test whether shortening the optimizer’s squared-gradient moving average from roughly 1,000 updates to 100 improves playing strength.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| beta2-0.99 | 996,000 | 60.0 | 2.43946 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| beta2-0.99 | 644 | 429/397/462 | -8.8 (-28.4, +11.2) | Failed |

Kept the incumbent.
