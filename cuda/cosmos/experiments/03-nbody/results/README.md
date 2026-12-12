# Raw results

Raw evidence only: files produced by the programs in this experiment, committed as produced. Never edit them by hand; if a run is wrong, keep it and note why in `EXPERIMENT.md`.

## Stage E00 (2026-12-09) — `e00/`

Produced by `benchmarks/e00_run.sh` and `benchmarks/e00_replicate_gpu.sh`; summarized by `benchmarks/e00_analyze.py` into `e00/summary.md` and `e00/summary_{gpu,cpu,errors}.csv` (derived, regenerable).

| File | Content |
|---|---|
| `e00/bench.jsonl` | One JSON line per (impl, N): all timing samples, median/p05/p95/min/max, resources, timestamps (10 s resolution — see EXPERIMENT.md §05) |
| `e00/correctness.jsonl`, `e00/correctness_log.txt` | Analytic checks and error sweep vs FP64 (per-particle percentiles, log10 histograms) |
| `e00/skipped.csv` | CPU runs skipped and why |
| `e00/telemetry.csv` | nvidia-smi, 100 ms, whole primary run |
| `e00/replicate_gpu/` | Replicate GPU sweep + sustained N = 100,000 window with ms timestamps and its own telemetry |
| `e00/compiler/`, `e00/compiler_rebuild/` | `ptxas -v`, PTX, SASS, `cuobjdump -res-usage`, nvcc version, build command (before/after the timestamp fix) |
| `e00/nsys/` | `nsys stats` CSVs and logs at N = 1,024, 16,384, 100,000 (reports themselves stay on the pod; see `profiling/README.md`) |
| `e00/sanitizer_*.txt`, `e00/sanitizer_summary.txt` | compute-sanitizer memcheck / initcheck / racecheck / synccheck |
| `e00/starter_make_test.txt` | Unmodified starter `--mode test` on sm_120 |
| `e00/environment.txt`, `e00/run_config.txt`, `e00/ncu_unavailable.txt` | Environment, OpenMP/cgroup settings, Nsight Compute blocker |
| `e00_run_console.txt` | Console output of the primary run |

## Stage E01 (2026-12-09/10) — `e01/`

Produced by `benchmarks/e01_run.sh` (sanitizer step re-run after a PATH fix) and a replicate sweep; summarized by `benchmarks/e01_analyze.py` into `e01/summary.md` and `e01/summary_{timing,speedup}.csv`.

| File | Content |
|---|---|
| `e01/bench.jsonl`, `e01/replicate/bench.jsonl` | One line per (N, config): interleaved kernel/e2e samples and stats, resources, occupancy, ms timestamps |
| `e01/correctness.jsonl`, `e01/correctness_log.txt` | E00 checks × 6 configs, partial-tile checks, bitwise tiled-vs-naive counts, error sweep incl. CPU 8-accumulator diagnostic |
| `e01/deviceinfo.jsonl` | Device limits and occupancy-API results per config |
| `e01/compiler/` | `ptxas -v`, PTX, SASS (both kernels), res-usage, nvcc version, build command, x86 disassembly of the OpenMP CPU loop |
| `e01/telemetry.csv`, `e01/replicate/telemetry.csv`, `e01/telemetry_t0_unix.txt` | nvidia-smi at 100 ms |
| `e01/nsys/` | `nsys stats` CSVs and logs at N = 1,024, 16,384, 100,000 (reports stay on the pod) |
| `e01/sanitizer_*.txt`, `e01/sanitizer_summary.txt`, `e01/sanitizer_summary_attempt1_path_error.txt` | compute-sanitizer racecheck / synccheck / memcheck / initcheck; failed first attempt kept |
| `e01/environment.txt`, `e01/run_config.txt`, `e01/ncu_unavailable.txt` | Environment, settings, Nsight Compute blocker |
| `e01_run_console.txt` | Console output of the main E01 run |

## Stage E02 (2026-12-10) — `e02/`

Produced by `benchmarks/e02_run.sh`; summarized by `benchmarks/e02_analyze.py` into `e02/summary.md` and `e02/summary_{timing,effects}.csv`.

| File | Content |
|---|---|
| `e02/bench.jsonl` | One line per (repeat tag, N, config) for 12 configs × 10 N × 3 repeats: interleaved samples, stats, useful and executed interactions, resources, timestamps |
| `e02/correctness.jsonl`, `e02/correctness_log.txt` | E00 checks × 12 configs, partial tiles, coincident particles, 2×2 bitwise comparisons (identical / signed-zero / substantive / non-finite), FP64 sweep |
| `e02/deviceinfo.jsonl` | Occupancy API per config |
| `e02/compiler/` | `ptxas -v`, PTX, SASS (4 kernels), res-usage, build command, CPU x86 disassembly |
| `e02/telemetry.csv`, `e02/soak_log.txt` | nvidia-smi at 100 ms for the whole run; heat-soak launches |
| `e02/nsys/` | `nsys stats` CSVs and logs (reports stay on the pod) |
| `e02/sanitizer_*.txt`, `e02/sanitizer_summary.txt` | compute-sanitizer racecheck / synccheck / memcheck / initcheck |
| `e02/environment.txt`, `e02/run_config.txt`, `e02/ncu_unavailable.txt` | Environment, settings, Nsight Compute blocker |
| `e02_run_console.txt` | Console output of the E02 run |

## Stage E03 (2026-12-10) — `e03/`

Memory-latency, ILP and TLP microbenchmarks (no N-body kernel runs). Produced by `benchmarks/e03_run.sh`; summarized by `benchmarks/e03_analyze.py` into `e03/summary.md`, `e03/summary_latency.csv`, `e03/sass_chain_check.json`, `e03/h6_inputs.json` and `e03/plots/`.

| File | Contents |
|---|---|
| `e03/control.jsonl` | clock64 pair overhead; dependent IADD.64 / FADD / FMUL / FFMA / rsqrt (non-FTZ and FTZ) chains, cycles and ns per op |
| `e03/shared.jsonl` | Dependent LDS.32 / LDS.128 chains (1 thread, warp broadcast, 32 conflict-free chains) |
| `e03/sweep.jsonl` | Global pointer chase: pattern (random / seq / page64k / page2m) × PTX cache operator × working set × threads (1 or 32); raw cycles and ns per load per sample |
| `e03/ilp.jsonl`, `e03/tlp.jsonl` | K independent chains per thread; W warps per SM (per-warp start/end reduced to loads per cycle and per-warp latency) |
| `e03/stream.jsonl` | N-body-like LDG.E.128.CONSTANT stream: N × step (16 / 128 B) × condition (after flush / back to back), pass 1 and pass 2 |
| `e03/compiler/` | `ptxas -v`, PTX, SASS, res-usage, nvcc version, build command |
| `e03/plots/` | Chase vs working set, cache operators, ILP/TLP, N-body stream vs shared |
| `e03/telemetry.csv`, `e03/run_log.txt` | nvidia-smi at 100 ms; per-mode progress lines with medians |
| `e03/sanitizer_*.txt`, `e03/sanitizer_summary.txt` | memcheck (shared, sweep, stream) and racecheck (TLP): all exit 0 |
| `e03/environment.txt`, `e03/run_config.txt`, `e03/deviceinfo.jsonl`, `e03/ncu_unavailable.txt` | Environment, settings, device properties, Nsight Compute blocker |
| `e03_run_console.txt` | Console output of the E03 run |

## Stage E04 (2026-12-11) — `e04/`

FTZ 2×2 (branchless naive/tiled × default/`-ftz=true`). Produced by `benchmarks/e04_run.sh`; summarized by `benchmarks/e04_analyze.py` into `e04/summary.md`, `e04/summary_{timing,effects}.csv` and `e04/plots/`.

| File | Contents |
|---|---|
| `e04/bench.jsonl` | One line per (repeat, N, config): 12 configs × 10 N × 3 repeats, interleaved samples, stats, resources, timestamps |
| `e04/sustain.jsonl`, `e04/sustain_log.txt` | 3 s single-configuration windows at N = 100,000 and 16,384 (power/clock attribution) |
| `e04/correctness.jsonl`, `e04/correctness_log.txt` | E02 checks × 12 configs, partial tiles, coincident particles, bitwise pairs B–A, D–C, C–A, D–B, FP64 sweep |
| `e04/diagnostics.jsonl`, `e04/diagnostics_log.txt` | Subnormal diagnostic workloads: FP64 values, per-config errors, zeroed/subnormal output counts, bitwise pairs |
| `e04/compiler/` | ptxas -v for each kernel TU, PTX and SASS for each TU (`e04_kernels_{default,ftz}.*`), res-usage, build commands |
| `e04/telemetry.csv`, `e04/telemetry_part2.csv` (+ `_t0_unix.txt`) | nvidia-smi at 100 ms for the first launch and for the resumed run |
| `e04/nsys/` | `nsys stats` CSVs and logs (reports stay on the pod) |
| `e04/sanitizer_*.txt`, `e04/sanitizer_summary.txt` | racecheck / synccheck / memcheck / initcheck on correctness, memcheck on diagnostics: all exit 0 |
| `e04/environment.txt`, `e04/run_config.txt`, `e04/deviceinfo.jsonl`, `e04/ncu_unavailable.txt` | Environment, settings (including the resume switches), occupancy API, Nsight Compute blocker |
| `e04_run_console_part1_stopped_at_rotate.txt`, `e04_run_console_part2.txt` | Console of the first launch (stopped by the rotate() bug after the repeat-1 sweep) and of the resumed run |

## Stage E05 (2026-12-11) — `e05/`

Multiple independent accumulators (K) vs unrolling (U): 17 kernels × B ∈ {64, 128, 256}. Produced by `benchmarks/e05_run.sh`; summarized by `benchmarks/e05_analyze.py` into `e05/summary.md`, `e05/summary_{timing,effects,accuracy}.csv` and `e05/plots/`.

| File | Contents |
|---|---|
| `e05/bench.jsonl` | One line per (repeat, N, config): 51 configs × 10 N × 3 repeats, interleaved samples, stats, K, U, registers, occupancy, timestamps |
| `e05/sustain.jsonl`, `e05/sustain_log.txt` | 3 s single-configuration windows at N = 100,000 and 16,384 for a 10-config subset at B = 256 |
| `e05/correctness.jsonl`, `e05/correctness_log.txt` | E00 checks × 51 configs, partial tiles/unroll remainders, coincident particles, within-K bitwise groups, FP64 sweep with condition-normalized errors, CPU 8-lane and K-lane diagnostics |
| `e05/challenge.jsonl`, `e05/challenge_log.txt` | Lattice, shell + interior, Plummer, two clusters, inversion cloud: errors, condition numbers, antisymmetry, bitwise groups, CPU diagnostics |
| `e05/compiler/` | ptxas -v, PTX, SASS of the single `-ftz=true` kernel TU, res-usage, build commands |
| `e05/telemetry.csv` (+ `_t0_unix.txt`) | nvidia-smi at 100 ms for the whole run |
| `e05/nsys/` | `nsys stats` CSVs and logs (reports stay on the pod) |
| `e05/sanitizer_*.txt`, `e05/sanitizer_summary.txt` | racecheck / synccheck / memcheck / initcheck on correctness, memcheck on challenge inputs: all exit 0 |
| `e05/environment.txt`, `e05/run_config.txt`, `e05/deviceinfo.jsonl`, `e05/ncu_unavailable.txt` | Environment, settings, occupancy API, Nsight Compute blocker |
| `e05_run_console.txt` | Console of the run (one launch) |

## Stage E06 (2026-12-11) — `e06/`

Cooperative force calculation: P ∈ {1, 2, 4, 8, 16, 32} threads per target, naive (`cn_pP`) and tiled (`ct_pP`) families × B ∈ {64, 128, 256}, plus E04/E05 controls (48 configs). Produced by `benchmarks/e06_run.sh`; summarized by `benchmarks/e06_analyze.py` into `e06/summary.md`, `e06/summary_{timing,effects,accuracy}.csv` and `e06/plots/`.

| File | Contents |
|---|---|
| `e06/bench.jsonl`, `e06/bench_gpu_log.txt`, `e06/soak_log.txt` | One line per (repeat, N, config): 48 configs × 10 N × 3 repeats, interleaved samples, stats, P, registers, occupancy, grid, timestamps |
| `e06/sustain.jsonl`, `e06/sustain_log.txt` | 3 s single-configuration windows at N = 100,000, 16,384 and 2,048 for a 9-config subset at B = 256 |
| `e06/correctness.jsonl`, `e06/correctness_log.txt` | E00 checks × 48 configs, partial groups/warps/tiles/remainders, coincident particles, within-K bitwise groups, FP64 sweep, CPU K-lane emulation up to 32 lanes |
| `e06/challenge.jsonl`, `e06/challenge_log.txt` | Lattice, shell + interior, Plummer, two clusters, inversion cloud: errors, net force, bitwise groups, CPU diagnostics |
| `e06/compiler/` | ptxas -v, PTX, SASS of the cooperative TU and of the E05 controls TU (both `-ftz=true`), res-usage, build commands |
| `e06/telemetry.csv` (+ `_t0_unix.txt`) | nvidia-smi at 100 ms for the whole run |
| `e06/nsys/` | `nsys stats` CSVs and logs (reports stay on the pod) |
| `e06/sanitizer_*`, `e06/sanitizer_summary.txt` | racecheck / synccheck / memcheck / initcheck on correctness, memcheck on challenge inputs: all exit 0 |
| `e06/environment.txt`, `e06/run_config.txt`, `e06/deviceinfo.jsonl`, `e06/ncu_unavailable.txt` | Environment, settings, occupancy API, Nsight Compute blocker |
| `e06_run_console.txt` | Console of the run (one launch) |

## Stage E07 (2026-12-11) — `e07/`

GPU-resident KDK leapfrog with the E00/E04/E05/E06 kernels (unchanged), FP32 vs FP64 state, FP64 GPU and CPU references: two-body, figure-eight, Plummer and cold-collapse workloads up to N = 100,000; end-to-end performance. Produced by `benchmarks/e07_run.sh`; rendered by `benchmarks/e07_render.py`; summarized by `benchmarks/e07_analyze.py` into `e07/summary.md`, `e07/summary_{runs,perf}.csv` and `e07/plots/`.

| File | Contents |
|---|---|
| `e07/check.jsonl`, `e07/check_log.txt` | GPU FP64 vs CPU FP64 force, potential and one step; FP32 kernels vs CPU FP64 (56 checks) |
| `e07/sweep_twobody.jsonl.gz` | Circular two-body orbit, 11 GPU configs + CPU FP64, 7 dt, 100 orbits; diagnostics every T/16 (gzip; 97 MB uncompressed) |
| `e07/sweep_figure8.jsonl` | Figure-eight, same configs, 5 dt, 10 periods |
| `e07/sweep_plummer1k.jsonl` | Plummer N = 1,024 vs CPU FP64 at every diagnostic (rms Δx, Δv) |
| `e07/sweep_decomp.jsonl` | N = 16,384 Plummer and collapse, 3 seeds, FP32/FP64 state, f64 control, 4 dt each |
| `e07/sweep_100k.jsonl` | N = 100,000 collapse and Plummer, 5 kernels, 2 dt each: energy, P, L, centre of mass, Lagrangian radii, density profile, force error, state hash |
| `e07/perf.jsonl`, `e07/perf_log.txt` | Steps/s, phase times, end-to-end time, diagnostic and snapshot cost, memory: N = 1,024 / 16,384 / 100,000 × 5 kernels × 3 repeats |
| `e07/render/` | `e07_collapse_100k.mp4` (simulation output: the N = 100,000 collapse rendered from snapshots), poster frame, collapse and Plummer montages, `snapshots_sub/` (10,000-particle subsample of every 10th frame) |
| `e07/snapshots_sha256.txt` | Hashes of the 302 full snapshots (346 MB, kept on the pod; archived outside the repository and verified in E08, see `e08/repro/archive_verification.txt`) |
| `e07/compiler/` | ptxas -v for every TU, harness and E00-wrapper SASS, res-usage, E00 kernel extraction check, build commands |
| `e07/telemetry.csv` (+ `_t0_unix.txt`) | nvidia-smi at 100 ms for the whole run |
| `e07/nsys/` | `nsys stats` CSVs of one perf pass (report stays on the pod) |
| `e07/sanitizer_*.txt`, `e07/sanitizer_summary.txt` | racecheck / synccheck / memcheck / initcheck on a short run of every kernel and state, memcheck on check mode: all exit 0 |
| `e07/environment.txt`, `e07/run_config.txt`, `e07/deviceinfo.jsonl`, `e07/ncu_unavailable.txt` | Environment, settings, device info, Nsight Compute blocker |
| `e07_run_console.txt` | Console of the run (one launch) |

## Stage E08 (2026-12-11/12) — `e08/`

External baseline (NVIDIA CUDA Samples `nbody`, commit `0ec046d`, unmodified and in a matched harness) and the final reproducibility review. Produced by `benchmarks/e08_external.sh`, `benchmarks/e08_run.sh`, `benchmarks/e08_window.sh`, `benchmarks/e08_repro.sh` and `benchmarks/e08_archive.sh`; summarized by `benchmarks/e08_analyze.py` into `e08/summary.md`, `e08/summary_{force,step}.csv` and `e08/plots/`.

| File | Contents |
|---|---|
| `e08/external/` | Provenance (commit, hashes, licence), CMake configure and verbose build logs, private-package list, the sample's own `-benchmark` output (`nvidia_benchmark.txt`), SASS and resource usage of the unmodified build |
| `e08/compiler/` | Harness build command, extraction check of the NVIDIA source (`nvidia_source_check.txt`), ptxas -v, SASS of every TU (NVIDIA with and without `-ftz=true`, E00, E04 FTZ-off, E05, E06), resource usage |
| `e08/force.jsonl`, `e08/force_log.txt` | Force-only times and accuracy, cube input, 15 configurations × 10 N × 3 repeats |
| `e08/force_plummer_acc.jsonl` | Force accuracy, Plummer input |
| `e08/step.jsonl`, `e08/step_log.txt` | Full-step times, 14 steppers × 10 N × 3 repeats × 5 rounds |
| `e08/padcheck.jsonl` | Zero-mass padding check (H0c) |
| `e08/evolve.jsonl`, `e08/evolve_log.txt` | N = 16,384 integrator comparison: KDK + E04, KDK + NVIDIA force, NVIDIA fused; Plummer and collapse, 3 dt, 3 seeds |
| `e08/momentum_f64state_100k.jsonl`, `e08/momentum_log.txt` | N = 100,000 FP64-state reruns of E07's momentum runs (E07 binary) |
| `e08/ejecta.jsonl`, `e08/ejecta_log.txt` | Cold collapse: unbound fraction, bound-set virial ratio, density centre, bound/unbound momentum, core velocity; state hashes |
| `e08/window_test.txt`, `e08/window_step.jsonl` | Follow-up: timed-window length, sample vs harness at N = 100,000 |
| `e08/repro/` | Reproducibility: `repro_report.txt` (hashes, snapshots, checks, perf), build/check/sweep/perf logs, `rerun_snapshots_sha256.txt`, `analyzer_regeneration.txt`, `render_regeneration.txt`, `archive_verification.txt`, `telemetry_post.csv` |
| `e08/telemetry.csv` (+ `_t0_unix.txt`), `e08/deviceinfo.jsonl`, `e08/run_config.txt` | Telemetry at 100 ms, device info, run settings |
| `e08/sanitizer_*.txt`, `e08/ncu_check.txt` | compute-sanitizer (all exit 0); Nsight Compute still `ERR_NVGPUCTRPERM` |
| `e08_run_console.txt`, `e08_post_console.txt` | Consoles of the main run and of the follow-up (window test, repro, render) |

## Starter-project files

Expected files (none exist yet):

| File | Produced by |
|---|---|
| `environment.txt` | `bash profiling/collect_environment.sh` |
| `test_output.txt` | `make test 2>&1 \| tee results/test_output.txt` |
| `naive_benchmark.csv` | `bash benchmarks/sweep.sh` |
| `cpu_benchmark.csv` | `./build/nbody --mode cpu-bench ...` |
| `trajectory.csv` | `./build/nbody --mode simulate ...` |

Git-ignored here (see `../../../.gitignore`): profiler reports, SQLite exports and PNG plots. Figures meant for the public article are exported to `../assets/`.

Because `benchmarks/sweep.sh` deletes `naive_benchmark.csv` before writing, archive a previous run (e.g. `naive_benchmark_YYYYMMDD.csv`) before re-running.
