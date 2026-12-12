# CUDA kernels

Kernels currently live in [`../src/nbody.cu`](../src/nbody.cu):

| Kernel | Status | Notes |
|---|---|---|
| `gravity_naive` | Baseline (not yet measured) | One thread per target particle *i*; loops over all *j* from global memory; FP32 with `rsqrtf`; block size 256 (`kBlock`) |
| `kick_drift`, `finish_kick` | Integrator | Leapfrog kick-drift-kick; launched separately, so the force kernel stays independently measurable |
| `gravity_tiled` | **Not started** | Planned after the baseline is validated and profiled: a shared `float4` tile per block, staged with `__syncthreads()`, sweeping tile sizes 64/128/256 |

Rules for new kernels:
- Keep the same numerical model and pass the same test suite (`make test`).
- Do not modify `gravity_naive` or the baseline CSV; add new kernels beside it.
- Log each attempt in `EXPERIMENT.md` §07 with its hypothesis and artifact.
