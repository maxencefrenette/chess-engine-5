# Fuse the feed-forward activation at inference

Reduce two-layer inference latency by adding the feed-forward bias and computing squared ReLU in one CUDA kernel.

End-to-end latency on the RTX 5070. Each batch size used 80 paired timings with alternating run order.

| Positions per batch | Original (ms) | Fused (ms) | Median paired reduction |
|---:|---:|---:|---:|
| 256 | 1.516 | 1.365 | 10.0% |
| 384 | 2.307 | 2.076 | 10.0% |
| 512 | 2.901 | 2.600 | 10.3% |
| 1,024 | 5.843 | 5.219 | 10.7% |

The reference and fused paths returned bit-identical legal-move probabilities, scores and draw probabilities on the sampled self-play boards. Adopted the fused kernel.

## Self-play throughput

Each version generated 500 games per seed at each visit budget. Both versions used the same two seeds and teacher, reversing run order for the second seed. Rates pool positions and time across seeds.

| Visits | Before (positions/s) | After (positions/s) | Change |
|---:|---:|---:|---:|
| 400 | 595.2 | 656.5 | +10.3% |
| 800 | 324.1 | 349.7 | +7.9% |
