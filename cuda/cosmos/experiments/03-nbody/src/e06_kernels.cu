// CUDA & COSMOS / Experiment 03 / Stage E06: cooperative force calculation, P threads per target particle.
// Compiled with the E04/E05 flags plus -ftz=true (see e06.mk); no other flag.
//
// Lane g (0 <= g < P) of a group handles sources j = g, g+P, g+2P, ... in increasing order, with one accumulator per
// coordinate and the E04/E05 interaction body. The P partial sums are combined with a butterfly
// __shfl_xor_sync(full mask, v, o, P) for o = 1, 2, 4, ...: lane 0 ends with ((s0+s1)+(s2+s3))+..., the balanced
// tree of src/e05_kernels.cu, so a P-thread kernel reproduces E05's K = P summation order exactly.
//
// Safety of the warp-level reduction:
// - P divides 32, and B is a multiple of 32, so a group never spans two warps and every warp is complete.
// - No thread returns early: threads whose target i >= n skip the interaction loop (partial sums 0) but still execute
//   every shuffle, so the full mask 0xffffffff is always correct. Only lane 0 of an active group writes.
// - width = P restricts each exchange to the lane's own group (laneMask < width).
// - The tiled kernel keeps every thread in the __syncthreads() loop (E04 structure); inactive threads load tiles too.
#include <cuda_runtime.h>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace e06 {

__device__ __forceinline__ void body(const float4 other, const float4 me, float eps2, float& ax, float& ay, float& az) {
    const float dx = other.x - me.x;
    const float dy = other.y - me.y;
    const float dz = other.z - me.z;
    const float r2 = dx*dx + dy*dy + dz*dz + eps2;
    const float inv_r = rsqrtf(r2);
    const float s = other.w * inv_r * inv_r * inv_r;
    ax += dx * s;
    ay += dy * s;
    az += dz * s;
}

template <int P>
__device__ __forceinline__ void group_reduce(float& ax, float& ay, float& az) {
#pragma unroll
    for (int o = 1; o < P; o *= 2) {
        ax += __shfl_xor_sync(0xffffffffu, ax, o, P);
        ay += __shfl_xor_sync(0xffffffffu, ay, o, P);
        az += __shfl_xor_sync(0xffffffffu, az, o, P);
    }
}

constexpr int U = 4;   // interactions per loop iteration (the compiler's unroll for the E04 kernels)

// Cooperative naive: sources read from global memory. A warp load fetches P consecutive float4 (one per lane of a
// group; groups of the same warp read the same addresses).
template <int P>
__global__ void coop_naive(const float4* __restrict__ positions, float4* __restrict__ acceleration, int n, float eps2) {
    static_assert(P >= 1 && P <= 32 && (32 % P) == 0, "P must divide 32");
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = t / P;
    const int g = t % P;
    const bool active = i < n;
    const float4 me = active ? positions[i] : make_float4(0.f, 0.f, 0.f, 0.f);
    float ax = 0.f, ay = 0.f, az = 0.f;
    if (active) {
        int j = g;
#pragma unroll 1
        for (; j + (U - 1) * P < n; j += U * P) {
#pragma unroll
            for (int u = 0; u < U; ++u) body(positions[j + u * P], me, eps2, ax, ay, az);
        }
#pragma unroll
        for (int u = 0; u < U - 1; ++u)
            if (j + u * P < n) body(positions[j + u * P], me, eps2, ax, ay, az);
    }
    group_reduce<P>(ax, ay, az);
    if (active && g == 0) acceleration[i] = make_float4(ax, ay, az, 0.f);
}

// Cooperative tiled: the block stages B sources per tile in shared memory (E04 structure); the B/P targets of the
// block share each tile. Tile base is a multiple of B (a multiple of P), so tile slot k holds source j with j = k mod P.
template <int P>
__global__ void coop_tiled(const float4* __restrict__ positions, float4* __restrict__ acceleration, int n, float eps2) {
    static_assert(P >= 1 && P <= 32 && (32 % P) == 0, "P must divide 32");
    extern __shared__ float4 tile[];
    const int tsize = static_cast<int>(blockDim.x);
    const int t = blockIdx.x * tsize + threadIdx.x;
    const int i = t / P;
    const int g = static_cast<int>(threadIdx.x) % P;
    const bool active = i < n;
    const float4 me = active ? positions[i] : make_float4(0.f, 0.f, 0.f, 0.f);
    float ax = 0.f, ay = 0.f, az = 0.f;
    for (int base = 0; base < n; base += tsize) {
        const int jl = base + threadIdx.x;
        if (jl < n) tile[threadIdx.x] = positions[jl];
        __syncthreads();
        const int count = min(tsize, n - base);
        if (active) {
            int k = g;
#pragma unroll 1
            for (; k + (U - 1) * P < count; k += U * P) {
#pragma unroll
                for (int u = 0; u < U; ++u) body(tile[k + u * P], me, eps2, ax, ay, az);
            }
#pragma unroll
            for (int u = 0; u < U - 1; ++u)
                if (k + u * P < count) body(tile[k + u * P], me, eps2, ax, ay, az);
        }
        __syncthreads();
    }
    group_reduce<P>(ax, ay, az);
    if (active && g == 0) acceleration[i] = make_float4(ax, ay, az, 0.f);
}

using KFn = void (*)(const float4*, float4*, int, float);
struct Entry { const char* name; KFn fn; bool tiled; int p; };
const Entry kTable[] = {
    {"cn_p1", coop_naive<1>, false, 1},   {"cn_p2", coop_naive<2>, false, 2},   {"cn_p4", coop_naive<4>, false, 4},
    {"cn_p8", coop_naive<8>, false, 8},   {"cn_p16", coop_naive<16>, false, 16}, {"cn_p32", coop_naive<32>, false, 32},
    {"ct_p1", coop_tiled<1>, true, 1},    {"ct_p2", coop_tiled<2>, true, 2},    {"ct_p4", coop_tiled<4>, true, 4},
    {"ct_p8", coop_tiled<8>, true, 8},    {"ct_p16", coop_tiled<16>, true, 16}, {"ct_p32", coop_tiled<32>, true, 32},
};
}  // namespace e06

namespace e06_api {
int count() { return static_cast<int>(sizeof(e06::kTable) / sizeof(e06::kTable[0])); }
int find(const std::string& name) {
    for (int i = 0; i < count(); ++i) if (name == e06::kTable[i].name) return i;
    return -1;
}
const char* name(int id) { return e06::kTable[id].name; }
bool tiled(int id) { return e06::kTable[id].tiled; }
int p(int id) { return e06::kTable[id].p; }
const void* fn(int id) { return reinterpret_cast<const void*>(e06::kTable[id].fn); }
void launch(int id, int grid, int block, const float4* pos, float4* a, int n, float eps2) {
    const auto& e = e06::kTable[id];
    e.fn<<<grid, block, e.tiled ? size_t(block) * sizeof(float4) : 0>>>(pos, a, n, eps2);
}
}  // namespace e06_api
