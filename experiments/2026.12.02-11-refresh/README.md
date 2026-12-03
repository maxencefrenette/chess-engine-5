# Refresh the piece-attack baseline

Test whether fresh 800-visit self-play produces a stronger successor.

The baseline generated 1,351,522 positions from 9,500 games. The successor trained on 1,004,900 of them for 18 epochs. Its budget included 42.8 minutes for the selected data and 17.2 minutes for training.

| Test | Pairs | Candidate visits | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---:|---|
| Data refresh [−5, +10] | 658 | 800 | 534/313/469 | +18.4 (-1.4, +37.8) | Passed |

Promoted the successor.
