# 400-visit pretraining, 800-visit finish

Test whether training first on 400-visit positions and finishing on 800-visit positions buys more useful training within 60 minutes.

Both datasets came from the same teacher. Generating 1,000 positions took 1.42s at 400 visits and 2.56s at 800 visits. Each phase ran for 18 epochs, with one cosine schedule across both phases. All held-out losses use the same 800-visit games.

| 400-visit share of steps | 400-visit positions | 800-visit positions | Datagen (min) | Training (min) | Policy loss | WDL loss | Total loss |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0% | 0 | 1,004,900 | 42.8 | 17.2 | 1.80120 | 0.56152 | 2.36271 |
| 50% | 597,500 | 597,500 | 39.6 | 21.9 | 1.80575 | 0.56418 | 2.36993 |
| 70% | 905,000 | 387,900 | 37.9 | 24.2 | 1.80870 | 0.56256 | 2.37125 |
| 85% | 1,171,000 | 206,600 | 36.4 | 24.8 | 1.81354 | 0.56031 | 2.37385 |

![Held-out total loss by share of cheap steps](loss.svg)

On 4,027 boards reached in at least two games at each depth, the two searches agreed on the most-visited move 88.4% of the time. Of those boards, 4,004 were in the first 25 plies.

All three candidates played the same 250 opening pairs. The highest-scoring one advanced to a gainer on fresh openings.

| 400-visit share | W/D/L | nElo (95% CI) |
|---:|---:|---:|
| 50% | 194/133/173 | +16.5 (-14.1, +47.0) |
| 70% | 197/118/185 | +10.3 (-20.2, +40.8) |
| 85% | 203/111/186 | +14.4 (-16.1, +44.9) |

![Playing strength by share of cheap steps](nelo.svg)

| Test | Pairs | Candidate visits | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---:|---|
| Gainer · 50% | 623 | 800 | 442/327/477 | -9.7 (-29.8, +10.7) | Failed |

Kept the 800-visit recipe.
