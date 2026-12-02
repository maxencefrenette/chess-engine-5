# Combined overnight playing strength

Measure the final checkpoint and search against the starting engine. The two fixed matches used separate opening seeds and 793 candidate visits against 800 baseline visits.

| Candidate | Opening pairs | W/D/L | nElo (95% CI) |
|---|---:|---:|---:|
| Final checkpoint and search | 1,150 | 1743/218/339 | **+297.6 (+283.4, +311.8)** |
| Final checkpoint with starting search | 250 | 386/46/68 | +335.0 (+304.5, +365.5) |

At batch 256, median inference time over ten paired benchmarks was 1.173 ms for the starting checkpoint and 1.184 ms for the final checkpoint. On the same 16,384 held-out positions from the final dataset, their policy losses were 1.9400 and 1.7959, respectively.
