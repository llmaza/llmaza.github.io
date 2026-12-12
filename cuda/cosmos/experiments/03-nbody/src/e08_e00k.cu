// Stage E08: the E00 kernel (gravity_naive, extracted verbatim from src/e00_baseline.cu by e08.mk, the same extraction
// as e07.mk), compiled with the E00/E07 flags. Same launcher as src/e07_e00k.cu plus a function pointer for the
// occupancy API.
#include <cuda_runtime.h>
namespace e00k {
#include "e07_e00_gravity_naive.inc"
}
void e00k_launch(int grid, int block, const float4* p, float4* a, int n, float eps2) {
    e00k::gravity_naive<<<grid, block>>>(p, a, n, eps2);
}
const void* e00k_fn() { return reinterpret_cast<const void*>(e00k::gravity_naive); }
