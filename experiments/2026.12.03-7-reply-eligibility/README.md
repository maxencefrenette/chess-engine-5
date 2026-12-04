# Lower the visit threshold for root moves and replies

Test whether lowering the minimum visit count for a move to enter the negamax comparison improves play. The same fraction of the most-visited move’s count applies at the root and when choosing the opponent’s reply.

| Candidate | Pairs | W/D/L | nElo (95% CI) |
|---|---:|---:|---:|
| 0.15 | 350 | 247/216/237 | +10.9 (-14.9, +36.7) |
| 0.4 | 350 | 221/227/252 | -27.9 (-53.7, -2.2) |

![Playing strength by minimum visit fraction](nelo.svg)

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| 0.15 | 1,256 | 854/858/800 | +14.6 (-0.3, +28.9) | Passed |

Lowered the threshold from 25% to 15% in playing search.
