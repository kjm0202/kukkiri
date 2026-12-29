// gfx1030 uses 32-lane waves. Launch one 256-thread block per input row.
extern "C" __global__ void quant(const unsigned short* x, signed char* q, float* s, int k) {
    const int t = threadIdx.x;
    const int offset = blockIdx.x * k;
    // Positive BF16 bit patterns have the same ordering as their float values.
    unsigned peak = 0;
    for (int j = t; j < k; j += 256)
        peak = max(peak, x[offset + j] & 0x7fffu);
    for (int d = 16; d; d >>= 1)
        peak = max(peak, __shfl_xor(peak, d, 32));
    __shared__ unsigned waves[8];
    __shared__ float scale;
    if ((t & 31) == 0)
        waves[t >> 5] = peak;
    __syncthreads();
    if (t < 32) {
        peak = t < 8 ? waves[t] : 0;
        for (int d = 4; d; d >>= 1)
            peak = max(peak, __shfl_xor(peak, d, 32));
        // PyTorch multiplies by a reciprocal when the divisor is a CPU scalar.
        if (t == 0)
            scale = max(__uint_as_float(peak << 16), 1.e-8f) * (1.f / 127.f);
    }
    __syncthreads();
    if (t == 0) s[blockIdx.x] = scale;
    for (int j = t; j < k; j += 256) {
        float value = __uint_as_float(unsigned(x[offset + j]) << 16);
        q[offset + j] = int(min(127.f, max(-127.f, nearbyintf(value / scale))));
    }
}

extern "C" __global__ void dequant(const int* y, const float* s, const float* w,
                                   float* out, int n) {
    const int col = blockIdx.x * 256 + threadIdx.x;
    if (col < n) {
        const int i = blockIdx.y * n + col;
        out[i] = float(y[i]) * s[blockIdx.y] * w[col];
    }
}

// Real LTX weights and activations are finite. Round at both BF16 boundaries
// (before and after adding bias), exactly as the eager Int8Linear forward does.
__device__ __forceinline__ unsigned short round_bf16(float x) {
    unsigned bits = __float_as_uint(x);
    if ((bits & 0x7fffffffU) > 0x7f800000U) return 0x7fc0;
    return (bits + 0x7fffU + ((bits >> 16) & 1)) >> 16;
}

extern "C" __global__ void dequant_bf16(const int* y, const float* s, const float* w,
                                       const unsigned short* bias, unsigned short* out, int n) {
    const int col = blockIdx.x * 256 + threadIdx.x;
    if (col < n) {
        const int i = blockIdx.y * n + col;
        unsigned short tmp = round_bf16(float(y[i]) * s[blockIdx.y] * w[col]);
        if (bias)
            tmp = round_bf16(__uint_as_float(unsigned(tmp) << 16)
                             + __uint_as_float(unsigned(bias[col]) << 16));
        out[i] = tmp;
    }
}
