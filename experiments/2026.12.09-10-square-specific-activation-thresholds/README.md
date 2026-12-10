# Square-specific feed-forward thresholds

Specialize which feed-forward neurons fire by learning a bias per rank or square. Frozen biases feed the existing fused CUDA activation kernel.

| Recipe | Positions | Budget (min) | Total held-out loss | Playing parameters |
|---|---:|---:|---:|---:|
| Incumbent | 847,400 | 58.9 | 2.40654 | 147,251 |
| ranks | 850,800 | 59.5 | 2.40113 | 149,043 |
| squares | 850,800 | 59.3 | 2.40284 | 163,379 |

The match benchmark at batch 256 measured 1.388 ms for the incumbent and 1.389 ms for ranks. Visit ranges were 600–1000 and 600–999, respectively.

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| ranks | 223 | 123/154/169 | -44.7 (-77.8, -11.5) | Failed |

Kept the incumbent.
