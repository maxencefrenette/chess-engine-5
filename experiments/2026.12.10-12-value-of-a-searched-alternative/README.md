# Learn the value of a searched alternative

Use the most-visited unplayed move with at least eight visits as an auxiliary WDL target when the next played position was not selected.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| Control | 828,400 | 59.1 | 2.39137 |
| Quarter weight | 828,400 | 59.2 | 2.39014 |
| Full weight | 828,400 | 59.1 | 2.38914 |

Generated both sources with the incumbent dataset’s teacher and seed. The control used the same new shards with alternative labels disabled.

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| Candidate vs same-data control | 400 | 254/264/282 | -16.2 (-40.3, +7.9) | Fixed |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| Candidate vs incumbent | 751 | 487/499/516 | -5.8 (-23.9, +12.7) | Failed |

Kept the incumbent.

The selected candidate received alternative WDL labels on 555,963 of 828,400 paid positions (67.1%).
