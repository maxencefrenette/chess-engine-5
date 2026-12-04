# Give deep self-play a larger share of training

Test whether using fewer 400-visit positions and more 800-visit positions improves on the equal mix.

| 400-visit share | 400-visit positions | 800-visit positions | Budget (min) | Held-out total loss |
|---:|---:|---:|---:|---:|
| 50% (incumbent) | 597,500 | 597,500 | 61.4 | 2.35929 |
| 20% | 210,100 | 840,300 | 58.8 | 2.36075 |
| 35% | 387,000 | 718,600 | 58.9 | 2.35845 |
| 45% | 515,600 | 630,100 | 59.6 | 2.35919 |

![Held-out loss by cheap-data share](loss.svg)

| Candidate | Pairs | W/D/L | nElo (95% CI) |
|---|---:|---:|---:|
| 20% | 300 | 187/176/237 | -35.5 (-63.3, -7.6) |
| 35% | 300 | 219/159/222 | -2.2 (-30.0, +25.7) |
| 45% | 300 | 173/180/247 | -53.2 (-81.0, -25.3) |

![Playing strength by cheap-data share](nelo.svg)

Kept the incumbent mix.
