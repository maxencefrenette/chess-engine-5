# Train on endings with exactly one result-preserving move

Test whether single-use four- and five-piece positions with a unique winning or drawing move can teach both policy and WDL.

Generated legal positions with at least two moves and exactly one move preserving the best WDL result. Probed every legal child using ChessTB WDL and DTZ. Each selected position supplied its unique move and exact WDL once during training. Scoring used the deep self-play holdout.

| EGTB positions | Self-play positions | EGTB generation charged (s) | Budget (min) | Held-out policy | Held-out WDL |
|---:|---:|---:|---:|---:|---:|
| 8,000 | 979,800 | 57.8 | 60.9 | 1.83001 | 0.61233 |
| 32,000 | 931,400 | 231.1 | 60.3 | 1.82937 | 0.60835 |

On 4,096 held-out tablebase positions, the 32,000-position model picked the unique move 89.4% of the time (incumbent 88.7%) and correctly classified WDL 73.9% of the time (incumbent 51.0%). Both checkpoints used FP32 for this diagnostic.

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| 32000 EGTB | 412 | 273/237/314 | -19.0 (-43.2, +5.5) | Failed |

Kept the incumbent.
