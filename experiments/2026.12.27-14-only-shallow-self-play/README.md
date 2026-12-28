# Use only 400-visit self-play

Test whether spending the entire generation budget on 400-visit games improves on the [4:1 mix](../2026.12.27-13-four-to-one-shared-epochs/).

Shared training seed `2830045000413333219`.

Dropping the 800-visit games bought 96,351 more positions from 837 additional games. The candidate’s held-out loss uses 400-visit games and the control’s uses 800-visit games, so the losses are not directly comparable.

| Arm | Positions | Budget (min) | Policy loss | WDL loss | Total loss |
|---|---:|---:|---:|---:|---:|
| Control | 1,091,310 | 59.9 | 1.82559 | 0.65426 | 2.47985 |
| Candidate | 1,187,661 | 60.0 | 1.81404 | 0.66873 | 2.48277 |

| Test | Pairs | W/D/L | nElo (95% CI) | Result |
|---|---:|---:|---:|---|
| Gainer | 500 | 355/361/284 | +33.1 (+11.6, +54.7) | Passed |

Promoted 400 visits throughout self-play. The gainer passed at 314 pairs.
