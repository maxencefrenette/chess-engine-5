# Reuse the first attention bias in both transformer layers

Test whether two full-width blocks can share a board-dependent square-pair bias and pass non-regression at matched inference time.

Smolgen computes the board-dependent bias once. Both attention blocks add it to their own query–key scores, and gradients from both blocks train the bias generator.

| Trunk width | Heads | FFN | Peak LR | Epochs | Positions | Budget (min) | Held-out loss |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 48 | 2 | 192 | 0.0022 | 24 | 864,800 | 59.8 | 2.44525 |
| 64 | 4 | 128 | 0.0022 | 20 | 958,600 | 59.0 | 2.41686 |

On 7,750 sampled held-out positions, the two-layer policy improved in every 40-ply band. The largest cross-entropy reduction was at plies 40–79 (1.9132 to 1.8780), and the smallest was at ply 120 onward (1.7704 to 1.7656).

The incumbent received 600–1,000 visits per move.

| Candidate | Pairs | Candidate visits | W/D/L | nElo (95% CI) |
|---|---:|---:|---:|---:|
| w48-h2 | 240 | 484–806 | 152/128/200 | -41.4 (-72.5, -10.2) |
| w64-h4 | 240 | 408–680 | 170/135/175 | -4.2 (-35.3, +27.0) |

In the fresh non-regression match the 64-wide candidate received 407–679 visits per move against 600–1,000 for the incumbent.

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| w64-h4 | 1,202 | 844/729/831 | -0.1 (-15.2, +14.4) | Passed |

Self-play from the candidate produced 784,000 charged training positions for its successor. Training ran for 20 epochs in 60.9 budget minutes.

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| Successor vs candidate | 391 | 294/235/253 | +20.9 (-4.3, +45.8) | Passed |

Promoted w64-h4.
