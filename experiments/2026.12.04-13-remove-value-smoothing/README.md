# Remove smoothing along the played line

Test whether the value target can use the current root WDL directly without smoothing it with later positions.

The held-out WDL target also uses the unsmoothed root, so the match decides the ablation.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| unsmoothed | 1,056,200 | 60.8 | 2.41391 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| unsmoothed | 1,817 | 1218/1190/1226 | -3.4 (-16.2, +8.6) | Passed |

Promoted the unsmoothed checkpoint and removed the backward pass over each game’s selected positions. Each target now mixes the current root WDL and the game outcome equally.
