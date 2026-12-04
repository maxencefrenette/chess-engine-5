# Tune how much the best reply contributes

Test whether adjusting the weight on the searched continuation improves play across the evaluation budget range.

| Candidate | Pairs | W/D/L | nElo (95% CI) |
|---|---:|---:|---:|
| 0.5 | 350 | 234/208/258 | -22.0 (-47.8, +3.7) |
| 0.9 | 350 | 233/217/250 | -16.5 (-42.3, +9.2) |

![Playing strength by continuation weight](nelo.svg)

All candidates scored below the incumbent in the gauntlet.
