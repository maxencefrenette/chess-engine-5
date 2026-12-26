# Remove pawn-file embeddings

Test whether the two-layer network can dispense with the learned table of pawn patterns and its custom CUDA kernel.

Seed `4974649874018051125`.

| Arm | Positions | Budget (min) | Held-out loss |
|---|---:|---:|---:|
| Control | 940,941 | 59.7 | 2.411514 |
| Treatment | 955,449 | 60.1 | 2.410856 |

| Test | Pairs | W/D/L | nElo (95% CI) | Result |
|---|---:|---:|---:|---|
| Candidate | 686 | 501/402/469 | +7.8 (-11.7, +27.0) | Passed |

Passed non-regression and promoted the model without the table. Training time per position fell 2.4%, allowing 14,508 more training positions. Inference time changed by 0.1%, so both models used equal visits.
