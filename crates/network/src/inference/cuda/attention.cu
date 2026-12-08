// Round at the same points as Candle's separate BF16 scale, add and softmax.
__device__ float round_bf16(float value) {
    unsigned short bits;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(bits) : "f"(value));
    return __uint_as_float((unsigned)bits << 16);
}

__device__ float read_bf16(unsigned short bits) {
    return __uint_as_float((unsigned)bits << 16);
}

__device__ float exp_bf16(float value) {
    // CUDA's BF16 hexp uses the upward-rounded log2(e) and approximate exp2.
    float exponent = value * __uint_as_float(0x3fb8aa3c);
    asm("ex2.approx.f32 %0, %0;" : "+f"(exponent));
    return round_bf16(exponent);
}

extern "C" __global__ void bias_softmax(const unsigned short* scores,
                                       const unsigned short* bias,
                                       unsigned short* output, float scale,
                                       unsigned rows) {
    const unsigned thread = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned row = thread / 32;
    if (row >= rows) return;
    const unsigned first = row * 64 + thread % 32;
    const unsigned second = first + 32;
    scale = round_bf16(scale);
    float a = round_bf16(round_bf16(read_bf16(scores[first]) * scale) + read_bf16(bias[first]));
    float b = round_bf16(round_bf16(read_bf16(scores[second]) * scale) + read_bf16(bias[second]));

    float maximum = fmaxf(a, b);
    for (int mask = 16; mask; mask >>= 1)
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, mask));

    a = exp_bf16(round_bf16(a - maximum));
    b = exp_bf16(round_bf16(b - maximum));
    float sum = a + b;
    for (int mask = 16; mask; mask >>= 1)
        sum += __shfl_xor_sync(0xffffffff, sum, mask);
    const float inv_sum = round_bf16(1.f / sum);
    output[first] = __float_as_uint(round_bf16(a * inv_sum)) >> 16;
    output[second] = __float_as_uint(round_bf16(b * inv_sum)) >> 16;
}
