// CUDA & COSMOS / Experiment 03 / Stage E05: multiple independent accumulators.
// This translation unit is compiled with -ftz=true and the E04 flags, and nothing else (see e05.mk).
//
// Baselines: the E04 kernels, included unchanged from src/e04_kernels.cuh into namespace e05_base, so E04 D
// (tiled, branchless, FTZ) and E04 B (naive, branchless, FTZ) are rebuilt with the same flags as the E05 variants.
//
// Variants: template <K, U>. U interactions per loop iteration (fully unrolled), K accumulators per coordinate,
// K divides U. Interaction j goes to accumulator (j mod K): the tile base is a multiple of B (a multiple of 16),
// the loop step is U (a multiple of K), so the accumulator index of interaction base+k+u is u mod K. Every
// accumulator therefore receives the same j values in the same increasing order for any U, B, tiled or naive.
// The interaction body is the E04 body, token for token. Partial sums are combined in a balanced pairwise tree:
//   K=8: ((a0+a1)+(a2+a3)) + ((a4+a5)+(a6+a7)).
// The outer loop is kept rolled (#pragma unroll 1) so that U, not the compiler, sets the unroll factor.
#include <cuda_runtime.h>
#include <cstddef>
#include <stdexcept>
#include <string>

#define E04_NS e05_base
#include "e04_kernels.cuh"
#undef E04_NS

namespace e05 {

template <int K>
__device__ __forceinline__ void reduce_tree(float (&a)[K]) {
#pragma unroll
    for (int w = 1; w < K; w *= 2)
#pragma unroll
        for (int r = 0; r < K; r += 2 * w) a[r] += a[r + w];
}

// One interaction, identical to the E04 body.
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

template <int K, int U>
__global__ void tiled_acc(const float4* __restrict__ positions, float4* __restrict__ acceleration, int n, float eps2) {
    static_assert(U % K == 0, "K must divide U");
    extern __shared__ float4 tile[];
    const int tsize = static_cast<int>(blockDim.x);
    const int i = blockIdx.x * tsize + threadIdx.x;
    const bool active = i < n;
    const float4 me = active ? positions[i] : make_float4(0.f, 0.f, 0.f, 0.f);
    float ax[K], ay[K], az[K];
#pragma unroll
    for (int q = 0; q < K; ++q) { ax[q] = 0.f; ay[q] = 0.f; az[q] = 0.f; }
    for (int base = 0; base < n; base += tsize) {
        const int jl = base + threadIdx.x;
        if (jl < n) tile[threadIdx.x] = positions[jl];
        __syncthreads();
        const int count = min(tsize, n - base);
        if (active) {
            int k = 0;
#pragma unroll 1
            for (; k + U <= count; k += U) {
#pragma unroll
                for (int u = 0; u < U; ++u) body(tile[k + u], me, eps2, ax[u % K], ay[u % K], az[u % K]);
            }
            // remainder (only in the last, partial tile): same accumulator assignment, guarded
#pragma unroll
            for (int u = 0; u < U - 1; ++u)
                if (k + u < count) body(tile[k + u], me, eps2, ax[u % K], ay[u % K], az[u % K]);
        }
        __syncthreads();
    }
    reduce_tree<K>(ax); reduce_tree<K>(ay); reduce_tree<K>(az);
    if (active) acceleration[i] = make_float4(ax[0], ay[0], az[0], 0.f);
}

template <int K, int U>
__global__ void naive_acc(const float4* __restrict__ positions, float4* __restrict__ acceleration, int n, float eps2) {
    static_assert(U % K == 0, "K must divide U");
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float4 me = positions[i];
    float ax[K], ay[K], az[K];
#pragma unroll
    for (int q = 0; q < K; ++q) { ax[q] = 0.f; ay[q] = 0.f; az[q] = 0.f; }
    int j = 0;
#pragma unroll 1
    for (; j + U <= n; j += U) {
#pragma unroll
        for (int u = 0; u < U; ++u) body(positions[j + u], me, eps2, ax[u % K], ay[u % K], az[u % K]);
    }
#pragma unroll
    for (int u = 0; u < U - 1; ++u)
        if (j + u < n) body(positions[j + u], me, eps2, ax[u % K], ay[u % K], az[u % K]);
    reduce_tree<K>(ax); reduce_tree<K>(ay); reduce_tree<K>(az);
    acceleration[i] = make_float4(ax[0], ay[0], az[0], 0.f);
}

using KFn = void (*)(const float4*, float4*, int, float);
struct Entry { const char* name; KFn fn; bool tiled; int k, u; };
// "t_e04" / "n_e04" are the E04 kernels (K = 1, compiler-chosen unroll).
const Entry kTable[] = {
    {"t_e04", e05_base::gravity_tiled_nocheck, true, 1, 0},
    {"t_k1u1", tiled_acc<1, 1>, true, 1, 1},
    {"t_k1u2", tiled_acc<1, 2>, true, 1, 2},
    {"t_k1u4", tiled_acc<1, 4>, true, 1, 4},
    {"t_k1u8", tiled_acc<1, 8>, true, 1, 8},
    {"t_k1u16", tiled_acc<1, 16>, true, 1, 16},
    {"t_k2u16", tiled_acc<2, 16>, true, 2, 16},
    {"t_k4u16", tiled_acc<4, 16>, true, 4, 16},
    {"t_k8u16", tiled_acc<8, 16>, true, 8, 16},
    {"t_k16u16", tiled_acc<16, 16>, true, 16, 16},
    {"t_k2u2", tiled_acc<2, 2>, true, 2, 2},
    {"t_k4u4", tiled_acc<4, 4>, true, 4, 4},
    {"t_k8u8", tiled_acc<8, 8>, true, 8, 8},
    {"n_e04", e05_base::gravity_naive_nocheck, false, 1, 0},
    {"n_k1u16", naive_acc<1, 16>, false, 1, 16},
    {"n_k4u16", naive_acc<4, 16>, false, 4, 16},
    {"n_k16u16", naive_acc<16, 16>, false, 16, 16},
};
}  // namespace e05

// Host interface used by src/e05_acc.cu.
namespace e05_api {
int count() { return static_cast<int>(sizeof(e05::kTable) / sizeof(e05::kTable[0])); }
int find(const std::string& name) {
    for (int i = 0; i < count(); ++i) if (name == e05::kTable[i].name) return i;
    throw std::runtime_error("unknown E05 kernel " + name);
}
const char* name(int id) { return e05::kTable[id].name; }
bool tiled(int id) { return e05::kTable[id].tiled; }
int k(int id) { return e05::kTable[id].k; }
int u(int id) { return e05::kTable[id].u; }
const void* fn(int id) { return reinterpret_cast<const void*>(e05::kTable[id].fn); }
void launch(int id, int grid, int block, const float4* p, float4* a, int n, float eps2) {
    const auto& e = e05::kTable[id];
    const size_t smem = e.tiled ? size_t(block) * sizeof(float4) : 0;
    e.fn<<<grid, block, smem>>>(p, a, n, eps2);
}
}  // namespace e05_api
