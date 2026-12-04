# Widen the gap between self-play search depths

Test whether 300- and 1,000-visit self-play make a stronger interleaved training set than 400 and 800 visits.

Both recipes used the same teacher. Training kept the incumbent’s source proportions and epochs, and used the measured generation costs to choose how many positions fit.

| Visits | Training positions | Epochs |
|---:|---:|---:|
| 300 | 562,600 | 18 |
| 1000 | 562,600 | 18 |

The candidate used 60.5 minutes of budget.

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| Gainer | 204 | 130/95/183 | -49.7 (-84.1, -15.0) | Failed |

Kept 400 and 800 visits.
