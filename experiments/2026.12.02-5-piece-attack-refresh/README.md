# Refresh self-play with piece-type attack maps

Test the successor trained on piece-type attack-map self-play for promotion using fresh opening pairs.

Generated 1,514,228 positions in 10,200 games. The successor trained on 1,004,600 positions for 18 epochs, using 59.9 minutes of budget.

| Test | Pairs | Candidate visits | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---:|---|
| Data refresh [−5, +10] | 552 | 800 | 487/199/418 | +21.9 (+0.4, +43.0) | Passed |

Promoted the successor.
