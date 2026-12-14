# Defer training loss transfers

Test whether collecting loss scalars on the GPU until a reporting boundary improves training throughput with identical metrics and playing weights.

| Loss readout | Training seconds per run | Median (s) |
|---|---|---:|
| baseline | 14.20, 14.16, 14.02, 14.11, 14.10, 14.27 | 14.14 |
| deferred | 13.79, 13.77, 13.91, 13.79, 14.19, 13.85 | 13.82 |

Each run trained 1,040 steps. All 53 playing tensors and the recorded losses matched exactly.

The longer check used 3,906 steps per run. Over 4 runs per method the median went from 52.47s to 51.74s (1.4% less training time). The standard training command also reproduced all weights and losses across an epoch boundary at 8,136 steps.

Kept deferred loss reads.
