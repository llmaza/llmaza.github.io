// Stage E08: NVIDIA CUDA Samples nbody device code (commit 0ec046d), compiled with the sample's own nvcc flags.
// The two .inc files are extracted verbatim by e08.mk from external/nvidia_cuda_samples_nbody (sha256-checked):
//   build/e08_nv_types.inc   vec3/vec4 traits from bodysystem.h
//   build/e08_nv_kernel.inc  bodysystemcuda.cu from `__constant__ float  softeningSquared;` to the end of integrateBodies
// Everything below the includes is E08 code (adaptations M1, M2 and the launch interface); nothing extracted is edited.
#include <cooperative_groups.h>
#include <cuda_runtime.h>

namespace cg = cooperative_groups;

// The translation unit is compiled twice (e08.mk): once with the sample's flags (namespaces nv / nv_api) and once with
// the same flags plus -ftz=true (adaptation M6, a flag-only control; namespaces nvftz / nvftz_api).
#ifndef NV_NS
#define NV_NS nv
#define NV_API nv_api
#endif

namespace NV_NS {
#include "e08_nv_types.inc"
#include "e08_nv_kernel.inc"

// M1: force-only wrapper. Same index computation and early return as integrateBodies, the unmodified computeBodyAccel,
// and a store of the acceleration in place of the integration. Requires n to be a multiple of blockDim.x (M2: the host
// pads with zero-mass particles), exactly as the sample requires.
template <typename T>
__global__ void forceOnly(typename vec4<T>::Type* __restrict__ accOut, typename vec4<T>::Type* __restrict__ oldPos,
                          unsigned int deviceNumBodies, int numTiles) {
    cg::thread_block cta = cg::this_thread_block();
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= deviceNumBodies) {
        return;
    }
    typename vec4<T>::Type position = oldPos[index];
    typename vec3<T>::Type accel = computeBodyAccel<T>(position, oldPos, numTiles, cta);
    accOut[index] = make_float4(accel.x, accel.y, accel.z, 0.0f);
}
}  // namespace NV_NS

namespace NV_API {
cudaError_t set_eps2(float eps2) { return NV_NS::setSofteningSquared(eps2); }
// n must be a multiple of block (checked by the caller).
void force(int block, const float4* pos, float4* acc, int n) {
    const int tiles = (n + block - 1) / block;
    NV_NS::forceOnly<float><<<n / block, block, size_t(block) * 4 * sizeof(float)>>>(acc, const_cast<float4*>(pos), n, tiles);
}
// The sample's own single-GPU launch (integrateNbodySystem, numDevices = 1, no PBO): offset 0, its grid, its smem size.
void integrate(int block, float4* newPos, float4* oldPos, float4* vel, int n, float dt, float damping) {
    const int numBlocks = (n + block - 1) / block;
    const int numTiles = (n + block - 1) / block;
    const int sharedMemSize = block * 4 * sizeof(float);
    NV_NS::integrateBodies<float><<<numBlocks, block, sharedMemSize>>>(newPos, oldPos, vel, 0, n, dt, damping, numTiles);
}
const void* force_fn() { return reinterpret_cast<const void*>(NV_NS::forceOnly<float>); }
const void* integrate_fn() { return reinterpret_cast<const void*>(NV_NS::integrateBodies<float>); }
}  // namespace NV_API
