# Refresh self-play with binary attack maps

Test the successor trained on binary attack-map self-play for promotion using fresh opening pairs.

Generated 1,509,052 positions in 10,500 games. The successor trained on 1,016,000 positions for 18 epochs, using 60.2 minutes of budget.

| Test | Pairs | Candidate visits | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---:|---|
| Data refresh [−5, +10] | 201 | 800 | 205/57/140 | +60.8 (+25.9, +95.6) | Passed |

Promoted the successor.
