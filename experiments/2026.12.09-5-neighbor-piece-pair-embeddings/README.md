# Learn embeddings for neighboring pieces

Test an exact chess adaptation of the [NanoGPT bigram lookup](https://github.com/KellerJordan/modded-nanogpt/pull/201) by adding a learned vector for the pieces on two neighboring squares.

| Recipe | Positions | Budget (min) | Total held-out loss | Playing parameters |
|---|---:|---:|---:|---:|
| Incumbent | 868,000 | 59.9 | 2.40311 | 134,563 |
| file_pairs | 849,400 | 63.0 | 2.40199 | 147,107 |
| cross_pairs | 755,200 | 59.9 | 2.41970 | 147,107 |

The match benchmark at batch 256 measured 1.385 ms for the incumbent and 1.447 ms for file_pairs. Visit ranges were 600–1000 and 574–957, respectively.

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| file_pairs | 268 | 160/168/208 | -35.5 (-65.6, -5.1) | Failed |

On the incumbent’s training subset, 54.2% of file lookups selected the same key and the ten most frequent keys accounted for 83.7% of lookups.

Kept the incumbent.
