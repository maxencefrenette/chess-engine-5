# Compact the training-only reply vocabulary

Remove unreachable source–destination and promotion outputs from the auxiliary reply decoder and spend the saved training time on additional positions.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| Incumbent | 858,400 | 59.7 | 2.38876 |
| compact | 856,800 | 59.6 | 2.39293 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| compact | 551 | 358/351/393 | -11.5 (-32.5, +9.8) | Failed |

Kept the incumbent.

The reply outputs fell from 4,352 to 1,856. The reference run processed 10,082 training positions/s and the compact run processed 10,100 positions/s.
