__device__ float base_feature(const unsigned char* b, unsigned int s, unsigned int c, unsigned int piece) {
    if (c < 13) return c == piece ? 1.0f : 0.0f;
    if (c == 13) return 0.0f;
    if (c < 18) return (float)((b[32] >> (c - 14)) & 1);
    if (c == 18) return b[33] == s ? 1.0f : 0.0f;
    if (c == 19) return __fdiv_rn((float)b[34], 100.0f);
    return (float)b[35] - 1.0f;
}

extern "C" __global__ void encode_boards(const unsigned char* boards, float* out, unsigned int count) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    unsigned int square = (i / 21) % 64;
    const unsigned char* b = boards + (i / (21 * 64)) * 36;
    out[i] = base_feature(b, square, i % 21, (b[square / 2] >> (4 * (square % 2))) & 15);
}

__device__ unsigned int attacking_pieces(const unsigned char* pieces, int square) {
    const int x = square % 8, y = square / 8;
    unsigned int roles = 0;
    const int knight_x[8] = {-2,-2,-1,-1,1,1,2,2};
    const int knight_y[8] = {-1,1,-2,2,-2,2,-1,1};
    for (int i = 0; i < 8; ++i) {
        int a = x + knight_x[i], b = y + knight_y[i];
        if ((unsigned)a >= 8 || (unsigned)b >= 8) continue;
        int p = pieces[8*b+a];
        if (p == 2 || p == 8) roles |= 1u << (p - 1);
    }
    for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx) {
        if (!(dx || dy)) continue;
        int a = x + dx, b = y + dy;
        for (int d = 1; (unsigned)a < 8 && (unsigned)b < 8; ++d, a += dx, b += dy) {
            unsigned int p = pieces[8*b+a];
            if (p == 0) continue;
            bool dark = p > 6;
            p -= dark ? 6 : 0;
            bool diagonal = dx && dy;
            if (p == 5 || p == (diagonal ? 3 : 4) ||
                (d == 1 && (p == 6 || (p == 1 && diagonal && dy == (dark ? 1 : -1)))))
                roles |= 1u << (p - 1 + 6 * dark);
            break;
        }
    }
    return roles;
}

// A block shares the decoded pieces and a 12-bit set of attackers for every square.
template<unsigned int channels, bool mobility = false>
__device__ void encode_attacks(const unsigned char* boards, float* out) {
    const unsigned char* b = boards + blockIdx.x * (mobility ? 100 : 36);
    __shared__ unsigned char pieces[64];
    __shared__ unsigned short attacks[64];
    unsigned int t = threadIdx.x;
    if (t < 64) pieces[t] = (b[t / 2] >> (4 * (t % 2))) & 15;
    __syncthreads();
    if (t < 64) attacks[t] = attacking_pieces(pieces, t);
    __syncthreads();
    out += blockIdx.x * (64 * channels);
    for (unsigned int i = t; i < 64 * channels; i += blockDim.x) {
        unsigned int s = i / channels, c = i % channels;
        if (mobility && c == 13) out[i] = (float)(signed char)b[36+s] * 0.25f;
        else if (c < 21) out[i] = base_feature(b,s,c,pieces[s]);
        else if (c < 23) out[i] = (attacks[s] & (63u << (6 * (c-21)))) != 0;
        else {
            unsigned int role = (c-23) % 6;
            unsigned int color = (c-23) / 6;
            out[i] = (attacks[s] >> (6*color + role)) & 1u;
        }
    }
}

extern "C" __global__ void encode_boards_attacks(const unsigned char* b, float* out, unsigned int) {
    encode_attacks<23>(b, out);
}
extern "C" __global__ void encode_boards_piece_attacks(const unsigned char* b, float* out, unsigned int) {
    encode_attacks<35>(b, out);
}

extern "C" __global__ void encode_boards_mobility(const unsigned char* b, float* out, unsigned int) {
    encode_attacks<35, true>(b, out);
}

extern "C" __global__ void decode_moves(const unsigned char* moves, unsigned int* decoded, unsigned int count) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    unsigned int mv = moves[2 * i] | (moves[2 * i + 1] << 8);
    unsigned int from = mv & 63, to = (mv >> 6) & 63, promotion = mv >> 12;
    decoded[i] = from * 64 + to;
    decoded[count + i] = promotion;
}
