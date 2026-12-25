# Mean pooling for the next position’s value

Test whether averaging square features can replace move-conditioned attention in the training-only WDL head.

Seed `4290872922628146647`.

| Arm | Positions | Budget (min) | Held-out loss |
|---|---:|---:|---:|
| Control | 933,208 | 60.6 | 2.397699 |
| Treatment | 940,861 | 60.3 | 2.399308 |

| Test | Pairs | W/D/L | nElo (95% CI) | Result |
|---|---:|---:|---:|---|
| Candidate | 830 | 555/575/530 | +4.3 (-13.4, +21.5) | Passed |

Passed non-regression. Removed the attention query and its 8,192 weights. Training time per position fell 4.0% in the benchmark.
