# Benchmark cheaper floating-point operations in training

Test whether reduced-precision matrix multiplication or a faster attention softmax reduces end-to-end step time.

Ran 1,030 steps on the same examples at batch 128. A synchronized profile spent 6.52 s in backward, 1.78 s in forward and loss, 0.83 s in input preparation and 0.37 s in AdamW. A separate 160-step CUDA trace counted 365 FP32 addition kernels per step.

| Variant | Training (s) | Changed playing tensors (of 38) |
|---|---:|---:|
| Packed FP32 control A | 8.28 | 0 |
| Packed FP32 control B | 8.27 | 0 |
| cuBLAS TF32 | 8.41 | 38 |
| Fused softmax with analytic gradient | 8.13 | 38 |
| Packed FP32 control C | 8.38 | 0 |

TF32 was slower. The fused softmax saved about 2% in the screening run and changed the weights. Kept the existing FP32 operations and prioritized the larger batch-size speedup.
