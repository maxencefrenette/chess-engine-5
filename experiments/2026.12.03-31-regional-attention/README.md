# Add a transformer layer over sixteen board regions

Test whether a second layer operating on 2×2 square averages can add depth at a lower inference cost.

Each of the 16 region tokens receives the mean of four square embeddings. Its update is added back to those squares. At batch 256 the incumbent took 1.179 ms and the regional model took 1.431 ms (1.21×).

Trained on 1,096,800 positions in 61.4 budget minutes. Held-out total loss was 2.41251.

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| Time-matched gainer | 1,395 | 985/813/992 | +1.4 (-12.2, +15.6) | Failed |

Kept the incumbent.
