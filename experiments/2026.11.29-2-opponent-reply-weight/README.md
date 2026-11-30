# Opponent-reply weight

Test whether giving more weight to predicting the opponent’s reply improves the deployed model.

All candidates were evaluated on the same 156,468 held-out positions.

| Opponent-reply weight | Unique positions | Budget (s) | Policy loss | WDL loss | Total loss |
|---:|---:|---:|---:|---:|---:|
| 0.15 | 994,000 | 3596 | 1.64181 | 0.64903 | 2.29084 |
| 0.25 | 994,000 | 3603 | 1.64924 | 0.64983 | 2.29907 |
| 0.4 | 994,000 | 3590 | 1.64857 | 0.65095 | 2.29952 |

![Held-out loss by opponent-reply weight](loss.svg)

Both challengers finished more than one run-to-run standard deviation above the incumbent’s total loss. Skipped the match.

Kept the incumbent.
