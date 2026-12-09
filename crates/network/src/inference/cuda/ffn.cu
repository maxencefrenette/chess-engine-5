// Round the bias addition to BF16 before applying the squared ReLU.
extern "C" __global__ void bias_relu_square(const unsigned short* raw, const unsigned short* bias,
                                             unsigned short* out, unsigned width, unsigned n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = __uint_as_float((unsigned)raw[i] << 16);
    float b = __uint_as_float((unsigned)bias[i % width] << 16);
    unsigned short bits;
    asm("cvt.rn.bf16.f32 %0,%1;" : "=h"(bits) : "f"(x+b));
    float pos = fmaxf(0.f, __uint_as_float((unsigned)bits << 16));
    asm("cvt.rn.bf16.f32 %0,%1;" : "=h"(bits) : "f"(pos*pos));
    out[i] = bits;
}
