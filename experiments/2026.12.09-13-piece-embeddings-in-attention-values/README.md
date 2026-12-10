# Inject piece embeddings into attention values

Test the [NanoGPT value embedding](https://github.com/KellerJordan/modded-nanogpt/tree/master/records/track_1_short/2024-12-04_ValueEmbed) in the second block, looking up a vector by piece identity alone or by piece and rank.

| Recipe | Positions | Budget (min) | Total held-out loss | Playing parameters |
|---|---:|---:|---:|---:|
| Incumbent | 847,400 | 58.9 | 2.40654 | 147,251 |
| piece | 800,400 | 59.5 | 2.40286 | 148,083 |
| piece-rank | 801,400 | 59.7 | 2.40594 | 153,907 |

The match benchmark at batch 256 measured 1.389 ms for the incumbent and 1.487 ms for piece. Visit ranges were 600–1000 and 560–934, respectively.

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| piece | 602 | 367/436/401 | -10.4 (-30.9, +10.4) | Failed |

Kept the incumbent.
