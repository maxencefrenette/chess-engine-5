# Model interactions between the played squares

Give the training-only reply decoder the elementwise product of the origin and destination embeddings.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| Square products | 840,000 | 60.0 | 2.39367 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| Square products | 423 | 262/284/300 | -18.5 (-42.5, +5.8) | Failed |

Kept the incumbent.
