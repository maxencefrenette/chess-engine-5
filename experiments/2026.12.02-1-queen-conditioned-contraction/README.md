# Separate feed-forward weights for queenless boards

Test whether specializing the feed-forward layer by queen presence improves playing strength per unit of inference time.

The two material groups share the expansion and output bias. Each board uses one of two contraction matrices, adding 16,384 weights at one contraction per board.

| Candidate | Self-play positions | Budget (s) | Policy loss | WDL loss | Total loss |
|---|---:|---:|---:|---:|---:|
| Baseline | 1,023,100 | 3599 | 1.77253 | 0.55374 | 2.32627 |
| Candidate | 1,023,100 | 3642 | 1.76609 | 0.55314 | 2.31923 |

| Test | Pairs | Candidate visits | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---:|---|
| Gainer | 520 | 744 | 406/186/448 | -13.2 (-34.9, +8.9) | Failed |

Kept the incumbent architecture.

An alternative cuBLAS implementation routed weight pointers directly. At batch 256, inference took 1.073× baseline time with gathered weights and 1.010× with pointers. All 220,796 policy and value outputs matched on 8,192 sampled boards.

Held-out policy loss on 7,001 queenless positions fell by 0.0069. It fell by 0.0054 on 9,383 positions with queens.
