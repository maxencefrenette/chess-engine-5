# Chess Engine 5 vs Stockfish 19 at batch 32 — partial

Measure whether the [batch size increase](../2026.12.28-6-uci-batch-size/README.md) and [CPU speedups](../2026.12.28-5-uci-cpu-throughput/README.md) improve the score against Stockfish 2600 at 10+0.1.

Stopped to release the hardware after **188 of 600 pairs**. The engine scored **61.04%**, up **5.04 percentage points** from the reference. The approximate 95% interval for the change runs from 0.0 to +10.1 points across independent opening samples. The size of the gain remains uncertain.

| Run | Pairs | W/D/L | Score | nElo vs Stockfish (95% CI) | Visits/move |
|---|---:|---:|---:|---:|---:|
| [Batch 4 reference](../2026.12.28-4-stockfish-benchmark/README.md) | 600 | 585/174/441 | 56.00% | +47.3 (+27.6, +67.0) | 7,769 |
| Batch 32, partial | 188 | 201/57/118 | 61.04% | +88.8 (+53.6, +124.0) | 19,555 |

Both runs used the same checkpoint, clock settings and Stockfish binary with 8 threads and 256 MiB of hash. All 376 completed games ended normally. The partial pentanomial counts were `[17, 16, 72, 33, 50]`. Game 377 was interrupted before the first move and excluded.

Opening seed `5286257299389238518`. [Settings](experiment.toml) · [Frozen files](results.toml)

Resume at pair 189 with `mise run experiment -- resume 2026.12.29-2-stockfish-benchmark`.
