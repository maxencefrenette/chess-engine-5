# Amplify the policy changes made by search

Test whether teaching a larger move-specific change away from the generating network’s prior improves playing strength.

For training, multiplied each move’s visit share by `clamp(visit_share / teacher_prior, 0.125, 8)^power` and renormalized over legal moves. Held-out policy targets used the original visit shares.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| Baseline | 868,000 | 59.9 | 2.40311 |
| power-0.15 | 861,400 | 58.7 | 2.40536 |
| power-0.35 | 861,400 | 58.7 | 2.41015 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| power-0.15 | 469 | 301/296/341 | -15.8 (-38.6, +7.4) | Failed |

Kept the incumbent.
