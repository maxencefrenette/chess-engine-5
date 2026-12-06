# Condition channel offsets on the board

Test whether a learned board-wide additive offset improves the existing multiplicative channel gate.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| scale-and-shift | 996,000 | 59.8 | 2.43681 |

At batch 256 the candidate took 1.276 ms versus 1.241 ms for the incumbent. Time matching gave the candidate 584–973 visits against 600–1,000.

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| Gainer vs incumbent | 1,464 | 1063/911/954 | +13.4 (-0.7, +26.7) | Passed |
| Non-regression, fresh self-play successor vs candidate | 1,082 | 752/679/733 | +1.3 (-14.7, +16.7) | Passed |

Promoted the scale-and-shift candidate.
