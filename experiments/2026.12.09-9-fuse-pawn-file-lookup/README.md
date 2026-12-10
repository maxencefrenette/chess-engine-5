# Fuse pawn-file lookup at inference

Test whether precomputing the projected pawn table and fusing lookup with the residual addition recovers its inference cost.

Alternated the original and fused paths on the same real self-play boards. Legal priors, WDL-derived scores and draw probabilities were bit-identical for both trained table widths at six batch sizes. Each listed median uses 40 timings per path with the promoted width-16 table.

| Batch | Original (ms) | Fused (ms) | Paired latency reduction |
|---:|---:|---:|---:|
| 17 | 0.826 | 0.752 | 9.0% |
| 128 | 0.783 | 0.750 | 4.2% |
| 256 | 1.429 | 1.368 | 4.3% |
| 384 | 2.170 | 2.086 | 3.9% |
| 512 | 2.696 | 2.601 | 3.5% |
| 1024 | 5.394 | 5.241 | 2.8% |

Adopted the fused lookup.

## Self-play throughput

Played the same openings with each implementation and reversed their run order for the second seed. Rates pool generated positions and elapsed generation time across both seeds.

| Visits | Games per implementation | Original positions/s | Fused positions/s | Change |
|---:|---:|---:|---:|---:|
| 400 | 1,000 | 628.0 | 658.6 | +4.9% |
| 800 | 850 | 326.8 | 345.6 | +5.8% |
