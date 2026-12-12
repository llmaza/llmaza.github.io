// CUDA & COSMOS / Experiment 03 / Stage E07: the E00 baseline force kernel, reused unchanged.
// build/e07_e00_gravity_naive.inc is extracted verbatim from src/e00_baseline.cu by e07.mk (sed, no edits), and the
// extraction is diffed against the copy in src/nbody.cu. This TU is compiled with the E00 flags (no -ftz).
#include <cuda_runtime.h>

namespace e00k {
#include "e07_e00_gravity_naive.inc"
}  // namespace e00k

void e00k_launch(int grid, int block, const float4* p, float4* a, int n, float eps2) {
    e00k::gravity_naive<<<grid, block>>>(p, a, n, eps2);
}
