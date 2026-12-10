# Route the final feed-forward projection by rank

Give each rank band its own expert in the final feed-forward contraction; each square uses only its own band’s matrix.

| Recipe | Positions | Budget (min) | Total held-out loss | Playing parameters |
|---|---:|---:|---:|---:|
| Incumbent | 868,000 | 59.9 | 2.40311 | 134,563 |
| 2-bands | 841,600 | 58.1 | 2.39946 | 142,819 |
| 4-bands | 841,600 | 58.3 | 2.40412 | 159,331 |

The match benchmark at batch 256 measured 1.389 ms for the incumbent and 1.479 ms for 2-bands. Visit ranges were 600–1000 and 563–939, respectively.

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| 2-bands | 316 | 194/198/240 | -28.3 (-56.0, -0.4) | Failed |

Kept the incumbent.
