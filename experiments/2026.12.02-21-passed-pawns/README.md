# Identify passed pawns

Test whether explicitly identifying passed pawns improves play.

An extra square feature marks a pawn when no enemy pawn is ahead on its file or either neighboring file.

| Candidate | Positions | Budget (min) | Policy loss | WDL loss | Total loss |
|---|---:|---:|---:|---:|---:|
| Incumbent | 1,195,000 | 61.4 | 1.79968 | 0.55961 | 2.35929 |
| Passed pawns | 1,195,000 | 61.4 | 1.80911 | 0.55998 | 2.36909 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| Gainer | 325 | 226/150/274 | -27.2 (-54.5, +0.4) | Failed |

Kept the original attack planes.
