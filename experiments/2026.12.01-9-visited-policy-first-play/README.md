# Explored policy mass and first-play value

The playing baseline values an unvisited move at its parent’s score minus 0.15. Test scaling the reduction by the square root of the prior probability mass of the moves already visited.

Fixed gauntlet on 400 shared opening pairs.

| Candidate | Visits | W/D/L | nElo (95% CI) |
|---|---:|---:|---:|
| 0.15 | 800 | 287/225/288 | -0.5 (-24.6, +23.6) |
| 0.25 | 800 | 313/191/296 | +8.7 (-15.4, +32.9) |
| 0.35 | 800 | 300/217/283 | +8.8 (-15.3, +32.9) |

![Playing strength by first-play reduction](nelo.svg)

| Test | Pairs | Candidate visits | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---:|---|
| Gainer · 0.35 | 893 | 800 | 650/461/675 | -3.5 (-20.3, +13.8) | Failed |

Kept the incumbent search settings.
