// CUDA & COSMOS / Experiment 03 / Stage E04: kernels compiled twice, once per FTZ setting.
// Included by src/e04_kernels_default.cu (no -ftz flag, as in E00-E02) and src/e04_kernels_ftz.cu (-ftz=true); the
// two translation units are otherwise compiled with identical flags. E04_NS names the namespace of each copy.
// The kernel bodies below are copied byte-for-byte from src/e02_selfcheck.cu (variants B and D there).
#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#ifndef E04_NS
#error "define E04_NS before including e04_kernels.cuh"
#endif
namespace E04_NS {

// Stage E02 variant B: gravity_naive without the self-interaction check (body otherwise identical).
__global__ void gravity_naive_nocheck(const float4* __restrict__ positions,
                                      float4* __restrict__ acceleration,
                                      int n, float eps2) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float4 me = positions[i];
    float ax = 0.f, ay = 0.f, az = 0.f;
    for (int j = 0; j < n; ++j) {
        const float4 other = positions[j];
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
    acceleration[i] = make_float4(ax, ay, az, 0.f);
}

// Stage E02 variant D: gravity_tiled without the self-interaction check (body otherwise identical).
// Partial tiles: the inner loop is bounded by count = min(B, n - base), so shared-memory slots that were
// not written in the last tile (stale data from the previous tile) are never read.
__global__ void gravity_tiled_nocheck(const float4* __restrict__ positions,
                                      float4* __restrict__ acceleration,
                                      int n, float eps2) {
    extern __shared__ float4 tile[];
    const int tsize = static_cast<int>(blockDim.x);
    const int i = blockIdx.x * tsize + threadIdx.x;
    const bool active = i < n;
    const float4 me = active ? positions[i] : make_float4(0.f, 0.f, 0.f, 0.f);
    float ax = 0.f, ay = 0.f, az = 0.f;
    for (int base = 0; base < n; base += tsize) {
        const int jl = base + threadIdx.x;
        if (jl < n) tile[threadIdx.x] = positions[jl];
        __syncthreads();
        const int count = min(tsize, n - base);
        if (active) {
            for (int k = 0; k < count; ++k) {
                const float4 other = tile[k];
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
        }
        __syncthreads();
    }
    if (active) acceleration[i] = make_float4(ax, ay, az, 0.f);
}

// Host-side launch and function-pointer helpers (no device code changes).
void launch(bool tiled, int grid, int block, size_t smem, const float4* p, float4* a, int n, float eps2) {
    if (tiled) gravity_tiled_nocheck<<<grid, block, smem>>>(p, a, n, eps2);
    else gravity_naive_nocheck<<<grid, block>>>(p, a, n, eps2);
}
const void* fn(bool tiled) {
    return tiled ? reinterpret_cast<const void*>(gravity_tiled_nocheck) : reinterpret_cast<const void*>(gravity_naive_nocheck);
}
}  // namespace E04_NS
