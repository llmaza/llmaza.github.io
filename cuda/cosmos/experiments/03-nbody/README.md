# Experiment 03 — Direct N-body gravity on CUDA

Starter kit implementing **a double-precision CPU force reference, naive FP32 CUDA force kernel, numerical tests, benchmark driver, and a simple leapfrog time integrator**. Shared-memory tiling is deliberately left for the next stage after profiling. No benchmark numbers are claimed.

## Directory layout
The starter keeps the reference, kernels and tests in one translation unit, `src/nbody.cu`, so that the build stays a single `nvcc` call. The protocol directories point into it until the code is split (after the baseline is validated, so the baseline source stays byte-identical):

| Directory | Contents |
|---|---|
| `src/` | `nbody.cu`: CPU FP64 reference, naive CUDA kernel, leapfrog kernels, tests, benchmark and simulation drivers |
| `reference/` | Pointer to the FP64 reference functions in `src/nbody.cu` |
| `kernels/` | Pointer to the CUDA kernels; future kernels (e.g. `gravity_tiled`) are documented here |
| `tests/` | What `make test` checks and its tolerances |
| `benchmarks/` | `sweep.sh` (baseline sweep), `plot_trajectory.py` |
| `profiling/` | `collect_environment.sh`; profiler commands and report references |
| `results/` | **Raw** outputs only (CSV, environment snapshot). Never edited by hand |
| `assets/` | Figures exported for the public article (`index.html`) |
| `EXPERIMENT.md` | Research notebook (13 sections) |
| `index.html` | Public article; cites only numbers that exist in `results/` |

Status: **in progress**. The baseline has not been run yet, and no numbers exist.

## Prerequisites
Linux + NVIDIA driver, CUDA Toolkit with `nvcc` and a supported GPU. To plot trajectories: `python3 -m pip install matplotlib`.

## GPU identification — do this first
```bash
nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv,noheader
nvcc --version
```
Potential 4500 variants: RTX A4500 (Ampere, SM 8.6), RTX 4500 Ada (SM 8.9), RTX PRO 4500 Blackwell (SM 12.0). For Blackwell, install a CUDA Toolkit version that supports SM 12.0.

## Compile
From this directory:
```bash
make ARCH=sm_86      # RTX A4500, Ampere
# OR make ARCH=sm_89 # RTX 4500 Ada
# OR make ARCH=sm_120 # RTX PRO 4500 Blackwell, supported toolkit required
```
Your exact compute capability should determine `ARCH`. A CUDA compile toolchain is required; `nvidia-smi` by itself is not enough.

## Test before measuring
```bash
make test
```
Tests include 2/32/257/1024-body FP32-vs-FP64 force comparisons and total-force symmetry. Independent FP64 CPU and FP32 CUDA two-body leapfrog orbits check relative energy drift. These tests do not prove long-term accuracy of large N-body trajectories; precision convergence and energy/momentum drift for large simulations are later steps.

## Run the baseline sweep
```bash
bash profiling/collect_environment.sh
./build/nbody --mode cpu-bench --n 1024 --iters 3
bash benchmarks/sweep.sh
cat results/naive_benchmark.csv
```
The scalar CPU FP64 run is a **correctness/reference timing**, not a claim against an optimized or parallel CPU implementation. The force kernel is timed using CUDA events. The timings exclude host-to-device copies, initialization, allocations and output CSV. Record end-to-end latency separately if needed. Avoid other GPU processes and monitor thermals/clocks.

**Do not start at 100,000.** Once stable at N=32,768 and after reviewing the profile, optionally run:
```bash
./build/nbody --mode bench --n 100000 --warmup 1 --iters 3 --out results/naive_benchmark.csv
```
N=100,000 is ~10 billion ordered interactions per force evaluation. There is no N-by-N force-matrix allocation.

## Simulate particle evolution
```bash
./build/nbody --mode simulate --n 1024 --steps 200 --dt 0.002 --snapshot 20
python3 benchmarks/plot_trajectory.py results/trajectory.csv
```
Writes sampled positions to `results/trajectory.csv` and an initial/final comparison plot to `results/trajectory.png`. Initial positions are a cold uniform cloud, not a self-consistent equilibrium galaxy. The integration is only a toy model and needs timestep convergence checks before making physical claims.

## Profiling — after collecting a clean baseline
```bash
nsys profile --trace=cuda,nvtx -o results/naive_nsys ./build/nbody --mode bench --n 16384 --warmup 3 --iters 5
ncu --set full --launch-skip 3 --launch-count 1 -o results/naive_ncu ./build/nbody --mode bench --n 16384 --warmup 3 --iters 1
```
Depending on your driver and system's permissions, GPU performance counters may need an administrator's permission. The profiler replay is **not** representative runtime; normal CUDA-event runs are the performance baseline. Nsight Compute metrics should establish actual DRAM transactions, memory throughput, cache hit rate, registers, achieved occupancy and stall reasons where supported.

## Next stage: your first optimized kernel
Implement a second `gravity_tiled` CUDA kernel, using one shared `float4` buffer per thread block and `__syncthreads()` to stage j-particle tiles. Keep the same numerical model and test suite. Sweep tile sizes (e.g. 64/128/256), measure performance across N, and profile the winning/losing configurations. Keep this experiment's unoptimized source and CSV unchanged for comparison.

## Primary reference
NVIDIA GPU Gems 3, Chapter 31: https://developer.nvidia.com/gpugems/gpugems3/part-v-physics-simulation/chapter-31-fast-n-body-simulation-cuda
