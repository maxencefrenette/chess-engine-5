# Speed up two-layer attention at inference

Reduce inference time by packing the query, key and value tensors together and fusing scaling, bias addition and softmax.

Median end-to-end inference latency on the RTX 5070, from 80 paired measurements per batch size with alternating run order.

| Positions per batch | Original (ms) | Both changes (ms) | Latency reduction |
|---:|---:|---:|---:|
| 256 | 1.877 | 1.532 | 18.4% |
| 384 | 2.873 | 2.339 | 18.6% |
| 512 | 3.616 | 2.956 | 18.2% |
| 1,024 | 7.535 | 5.924 | 21.3% |

At batch 256, packing Q/K/V alone reduced latency by 7.1% and fusing softmax alone by 11.2%. Policy, score and draw predictions matched bit for bit on the benchmark positions.

In 500 self-play games per build at 400 visits, throughput went from 487.6 to 573.0 positions/s (+17.5%).
