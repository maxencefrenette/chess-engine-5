# Policy prior temperature

Test sharper policy priors with the current playing exploration constant. The incumbent setting was 2.

Fixed gauntlet on 450 shared opening pairs (seed 3170).

| Policy prior temperature | Candidate visits | W/D/L | nElo (95% CI) |
|---:|---:|---:|---:|
| 1.55 | 800 | 293/254/353 | -28.6 (-51.3, -5.8) |
| 1.8 | 800 | 317/226/357 | -19.4 (-42.2, +3.3) |

![Playing strength by policy prior temperature](nelo.svg)

Kept 2.
