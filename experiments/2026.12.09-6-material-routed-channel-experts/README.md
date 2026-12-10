# Route board context through one material expert

Test whether a shared board gate benefits from a specialized residual matrix selected once per position by remaining piece count.

| Recipe | Positions | Budget (min) | Total held-out loss | Playing parameters |
|---|---:|---:|---:|---:|
| Incumbent | 868,000 | 59.9 | 2.40311 | 134,563 |
| 2-experts | 837,600 | 58.2 | 2.40518 | 142,755 |
| 4-experts | 837,600 | 58.2 | 2.41449 | 150,947 |

The match benchmark at batch 256 measured 1.386 ms for the incumbent and 1.423 ms for 2-experts. Visit ranges were 600–1000 and 584–974, respectively.

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| 2-experts | 242 | 147/144/193 | -40.2 (-71.9, -8.4) | Failed |

On the incumbent’s 868,000 selected positions, the four experts would receive 41.6%, 23.0%, 20.2% and 15.2% of boards, from least to most material. All four had substantial training support.

Kept the incumbent.
