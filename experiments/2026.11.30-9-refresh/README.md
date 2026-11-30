# Fresh self-play from the wider baseline

Test whether refreshing self-play from the current baseline improves its successor. Generated 1,347,464 positions from 10,000 games and trained on 888,900 for 18 epochs (3596 seconds of budget).

| Test | Pairs | Candidate visits | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---:|---|
| Data refresh [−5, +10] | 252 | 800 | 168/110/226 | -43.2 (-74.3, -12.0) | Failed |

Kept the teacher.
