# Taper auxiliary supervision across training

Linearly reduce the three training-only loss weights from 1.5 to 0.5 times their base settings while preserving their mean across optimizer steps.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| Half taper | 833,200 | 59.6 | 2.38906 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| Half taper | 380 | 231/257/272 | -21.9 (-47.3, +3.7) | Failed |

Kept the incumbent.
