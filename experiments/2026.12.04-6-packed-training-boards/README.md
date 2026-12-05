# Encode packed training boards on the GPU

Measure whether sharing the inference board encoder speeds up training while preserving every checkpoint weight.

Both implementations trained on identical shuffled examples and targets. The candidate sends 37 bytes per board to the existing CUDA encoder instead of uploading 64 × 35 FP32 features. At the current row count, this also avoids storing about 9.8 GiB of expanded board features for training and held-out positions.

| Optimizer steps | Original training (s) | Packed training (s) | Reduction in mean time |
|---:|---:|---:|---:|
| 1,030 | 8.64, 8.70 | 8.28, 8.27, 8.38 | 4.2% |
| 4,126 | 34.71 | 33.14, 32.87 | 4.9% |

All 38 playing tensors matched byte-for-byte at both checkpoints. Held-out losses and every recorded training loss matched exactly. Kept packed board inputs.
