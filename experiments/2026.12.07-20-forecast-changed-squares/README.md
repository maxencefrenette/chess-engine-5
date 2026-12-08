# Predict which squares will change over four plies

Train square embeddings to anticipate where pieces will move or be captured. Use four-ply pairs only when both positions were paid for and selected.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| weight-0.04 | 990,400 | 61.7 | 2.43745 |
| weight-0.12 | 990,400 | 61.5 | 2.43979 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| weight-0.04 | 647 | 431/399/464 | -8.6 (-28.1, +11.3) | Failed |

Kept the incumbent.
