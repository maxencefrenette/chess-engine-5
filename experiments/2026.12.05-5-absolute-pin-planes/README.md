# Identify pieces pinned to a king

Test whether marking absolutely pinned pieces of each color gives the transformer useful tactical information beyond its piece-type attack maps.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| pinned-pieces | 1,002,000 | 59.9 | 2.43441 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| pinned-pieces | 420 | 260/281/299 | -19.0 (-43.2, +5.5) | Failed |

Kept the incumbent.
