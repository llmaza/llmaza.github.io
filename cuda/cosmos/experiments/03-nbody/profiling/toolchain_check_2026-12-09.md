# Toolchain check: 2026-12-09

Pre-experiment environment check on the primary research GPU. This is not a benchmark: no N-body code was compiled or run. Raw command output: [`environment_2026-12-09.txt`](environment_2026-12-09.txt).

## Environment

| Item | Value |
|---|---|
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32,623 MiB |
| Compute capability | **12.0** → build with `make ARCH=sm_120` (the Makefile default `sm_89` is wrong for this GPU) |
| Max clocks / power limit | SM 3090 MHz, memory 14001 MHz, 200 W (as reported by `nvidia-smi`) |
| NVIDIA driver | 595.112.07 (supports CUDA 13.2) |
| CUDA Toolkit / nvcc | 12.8 (V12.8.93), `/usr/local/cuda-12.8` |
| Nsight Systems | 2025.6.3 |
| Nsight Compute | 2025.1.1 |
| compute-sanitizer | 2025.1.0 |
| Python / PyTorch / Triton | 3.12.3 / 2.8.0+cu128 (sees the GPU, capability (12, 0)) / 3.4.0 |
| OS / CPU / RAM | Ubuntu 24.04.5, kernel 6.8, 64 CPUs, 251 GiB |
| Persistent disk | `/workspace`: network volume, 1.0 PB reported, ~0% used |
| Container disk | `/`: 50 GB, 41 GB used, **9.8 GB free** |
| Scratch | `/dev/shm`: 29 GB, **mounted noexec** (binaries cannot run there); `/tmp` is on the container disk |

## Smoke test (`smoke-test/vadd.cu`)

A minimal vector-add kernel (2²⁰ floats, managed memory), compiled natively for this GPU:

| Step | Command | Outcome |
|---|---|---|
| Compile | `nvcc -O2 -arch=sm_120 -lineinfo vadd.cu -o vadd` | ✅ native `sm_120` cubin produced |
| Run + verify | `./vadd` | ✅ `device=NVIDIA RTX PRO 4500 Blackwell sm_120 err=no error mismatches=0` |
| Memory check | `compute-sanitizer --tool memcheck ./vadd` | ✅ `ERROR SUMMARY: 0 errors` |
| Timeline | `nsys profile --trace=cuda -o vadd_nsys ./vadd` | ✅ report generated; `nsys stats` lists the `vadd` kernel |
| Kernel profile | `ncu --set basic -k vadd -c 1 -o vadd_ncu ./vadd` | ❌ **`ERR_NVGPUCTRPERM`**, no report written |
| Kernel profile, no-counter sections | `ncu --section LaunchStats --section Occupancy ...` | ❌ same error |

The smoke-test timing from `nsys` (one cold launch with managed-memory page faults) is not a performance result and is deliberately not recorded here.

## Blocker: Nsight Compute performance counters

- The driver parameter `RmProfilingAdminOnly: 1` limits GPU performance counters to administrators.
- The pod's root user does not have `CAP_SYS_ADMIN` inside the container, so it doesn't count as an administrator for this check.
- The parameter belongs to the host driver and is read-only from inside the container. There is no fix from within the pod.

Impact on experiment 03:
- **Unaffected:** correctness tests, CUDA-event baselines, compute-sanitizer and Nsight Systems timelines.
- **Blocked:** Nsight Compute counters (DRAM throughput, cache hit rates, stall reasons, achieved occupancy), which section 06 of `EXPERIMENT.md` needs.

Options, any of which needs action outside the pod:
1. Ask the provider for a pod or template with profiling enabled. The host needs `NVreg_RestrictProfilingToAdminUsers=0`, or the container needs `--cap-add=SYS_ADMIN`.
2. Profile on another machine where counters are allowed; note the hardware difference in the notebook.
3. Proceed with the baseline now, and defer the bottleneck analysis until counters are available. Static resource usage (registers, shared memory) is still available from `nvcc -Xptxas -v` and `cuobjdump`.

## Notes for the baseline run
- Build with `make ARCH=sm_120`.
- Run from a directory on the container disk or under `/workspace`, not `/dev/shm`.
- Keep large profiler reports out of git; the container disk has only about 10 GB free.
