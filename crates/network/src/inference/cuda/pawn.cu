// Each file selects one vector, shared by all eight squares in that file.
extern "C" __global__ void pawn_file_add(const unsigned short *base, const unsigned short *board,
    const unsigned short *table, unsigned short *out, unsigned width, unsigned channels) {
    __shared__ unsigned codes[8];
    unsigned t = threadIdx.x;
    if (t < 8) {
        unsigned code = 0;
        for (int rank = 6; rank >= 1; --rank) {
            const unsigned short *square = board + (((size_t)blockIdx.x*64 + 8*rank + t)*channels);
            code = 3*code + (square[7] ? 2u : (square[1] ? 1u : 0u));
        }
        codes[t] = code;
    }
    __syncthreads();
    size_t offset = (size_t)blockIdx.x * 64 * width;
    for (unsigned i=t; i<64*width; i+=blockDim.x) {
        float x = __uint_as_float((unsigned)base[offset+i]<<16);
        float y = __uint_as_float((unsigned)table[codes[(i/width)%8]*width+i%width]<<16);
        unsigned short bits;
        asm("cvt.rn.bf16.f32 %0,%1;" : "=h"(bits) : "f"(x+y));
        out[offset+i]=bits;
    }
}
