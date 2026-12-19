// Each warp gets 256 words per iteration. Stride alters sectors, not row pitch.
extern "C" __global__ void gather(const volatile unsigned* a, unsigned* b,
                                 int stride, int rounds) {
    unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned warp = id >> 5, lane = id & 31;
    unsigned acc = 0;
    #pragma unroll 1
    for (int r=0; r<rounds; ++r) {
        unsigned idx = (r * (gridDim.x * blockDim.x / 32) + warp)*256 + lane*stride;
        acc += a[idx];
    }
    b[id] = acc;
}
extern "C" __global__ void chase(const volatile unsigned* next, unsigned long long* out,
                                int n, unsigned first) {
    unsigned j = first;
    unsigned long long start = clock64();
    #pragma unroll 1
    for (int i=0; i<n; ++i) j = next[j];
    // Make the final dependency visible before reading the clock.
    if(j != 0xffffffffu) out[0] = clock64() - start;
    out[1] = j;
}
