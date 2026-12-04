# Explore root moves according to their WDL variance

Test whether the search should spend more root visits on moves with uncertain outcomes. Multiply the exploration bonus by `1 + c × (child variance − root variance)`, clipped to 0.5–1.5. Unvisited moves retain their usual bonus.

| Candidate | Pairs | W/D/L | nElo (95% CI) |
|---|---:|---:|---:|
| Higher variance | 350 | 215/235/250 | -26.6 (-52.4, -0.9) |
| Lower variance | 350 | 225/223/252 | -19.7 (-45.5, +6.0) |

All candidates scored below the incumbent in the gauntlet.
