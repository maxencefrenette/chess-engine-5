# Policy temperature at the root

Tune the prior temperature independently at the root while keeping it at 2.0 throughout the rest of the tree. Promoted subtrees are retempered when they reach the root.

Fixed gauntlet on 400 shared opening pairs.

| Candidate | Visits | W/D/L | nElo (95% CI) |
|---|---:|---:|---:|
| 1.35 | 800 | 259/206/335 | -41.0 (-65.1, -16.9) |
| 2.7 | 800 | 286/219/295 | -5.0 (-29.1, +19.1) |
| 3.6 | 800 | 294/198/308 | -7.6 (-31.7, +16.5) |

![Playing strength by root policy temperature](nelo.svg)

Kept the root temperature at 2.0.
