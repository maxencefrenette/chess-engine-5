# End decided self-play games early

Test whether stopping games with a clear winner lets the model learn from more games within budget.

Both arms generated 20,600 games with the same teacher and seed `4034701418823494259`. The candidate stopped when four consecutive searches favored the same player with |Q| ≥ 0.985. Every third game played to the end. Applying this rule to the control would have flagged 6,905 games, of which 95 ended in draws and eight in losses for the predicted winner.

| Arm | Plies per game | Training games | Training positions | Budget (min) |
|---|---:|---:|---:|---:|
| Control | 157.6 | 6,396 | 1,010,477 | 60.8 |
| Early stopping | 123.9 | 8,333 | 1,023,028 | 60.0 |

The gainer passed at 329 pairs. After 500 pairs the candidate scored 400/294/306 W/D/L and **+39.8 nElo (95% CI +18.2 to +61.3)**.

Promoted early stopping. It increased the number of training games by 30%.
