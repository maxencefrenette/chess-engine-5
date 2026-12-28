# Compact castling planes

Test whether packing the 35 board features into 32 channels improves playing strength at matched inference time.

Shared training seed `301799680333631888`.

Dropped the unused side-to-move channel and encoded castling on one plane per player. Files a–d carry queenside rights and e–h carry kingside rights.

| Arm | Positions | Budget (min) | Policy loss | WDL loss | Total loss |
|---|---:|---:|---:|---:|---:|
| Control | 1,022,965 | 59.2 | 1.82490 | 0.67572 | 2.50063 |
| Candidate | 1,022,965 | 59.1 | 1.82386 | 0.67745 | 2.50131 |

| Test | Pairs | W/D/L | nElo (95% CI) | Result |
|---|---:|---:|---:|---|
| Gainer | 248 | 143/165/188 | -39.1 (-70.4, -7.6) | Failed |

Kept the original inputs. Training and inference times fell by less than 1%, and the gainer failed.
