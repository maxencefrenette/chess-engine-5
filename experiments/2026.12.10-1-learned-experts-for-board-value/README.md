# Learn which expert evaluates each board

Route the pooled board to one learned value expert, adding its confidence-weighted hidden projection to the shared value head.

| Recipe | Positions | Budget (min) | Total held-out loss | Playing parameters |
|---|---:|---:|---:|---:|
| Incumbent | 847,400 | 58.9 | 2.40654 | 147,251 |
| 2-experts | 855,600 | 61.6 | 2.40305 | 149,429 |
| 4-experts | 855,600 | 61.0 | 2.40451 | 151,607 |

The match benchmark at batch 256 measured 1.389 ms for the incumbent and 1.417 ms for 2-experts. Visit ranges were 600–1000 and 588–981, respectively.

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| 2-experts | 248 | 140/169/187 | -39.1 (-70.4, -7.6) | Failed |

Kept the incumbent.

## Expert utilization

Measured which expert the trained router selected on every 17th held-out position.

| Model | Positions | Share routed to each expert |
|---|---:|---|
| 2-experts | 8,186 | 28.4%, 71.6% |
| 4-experts | 8,186 | 20.3%, 61.6%, 6.1%, 12.0% |
