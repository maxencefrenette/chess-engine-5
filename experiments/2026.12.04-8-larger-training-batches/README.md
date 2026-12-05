# Train with twice as many positions per optimizer step

Test whether batch 256 gains playing strength when its throughput savings buy more self-play positions at fixed epochs.

At batches 64, 128, 256 and 512, the screening benchmark trained on 7,973, 15,266, 22,277 and 21,849 positions/s, respectively. Selected batch 256. The incumbent trained on 1,056,200 positions at batch 128.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| LR 0.0028 | 1,195,200 | 58.5 | 2.41576 |
| LR 0.004 | 1,195,200 | 58.6 | 2.41416 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| LR 0.004 | 572 | 374/361/409 | -10.9 (-31.6, +10.1) | Failed |

Kept the incumbent.
