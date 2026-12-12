# Profiling

**Environment check 2026-12-09:** [toolchain_check_2026-12-09.md](toolchain_check_2026-12-09.md) (summary and blocker), [environment_2026-12-09.txt](environment_2026-12-09.txt) (raw output), [smoke-test/vadd.cu](smoke-test/vadd.cu). Nsight Compute is currently **blocked** on the pod (`ERR_NVGPUCTRPERM`).

- `collect_environment.sh` records the GPU, driver, `nvcc`, profilers, git revision and OS in `../results/environment.txt`. Run it before every benchmark session.
- Profile **after** a clean baseline exists. Commands (from the starter README):

```bash
nsys profile --trace=cuda,nvtx -o results/naive_nsys ./build/nbody --mode bench --n 16384 --warmup 3 --iters 5
ncu --set full --launch-skip 3 --launch-count 1 -o results/naive_ncu ./build/nbody --mode bench --n 16384 --warmup 3 --iters 1
```

Profiler replay timings are **not** performance results; the CUDA-event runs are the baseline. Report files (`*.nsys-rep`, `*.ncu-rep`) are git-ignored because of size. For each report, record its name, the command, the date and where the file is stored in the table below, and copy the key metrics (with units) into `EXPERIMENT.md` §06.

| Report | Command | Date | Stored at |
|---|---|---|---|
| `e00_gpu_n1024.nsys-rep` (+ `.sqlite`) | `nsys profile --trace=cuda,osrt -o e00_gpu_n1024 ./build/e00_baseline --mode bench --impl gpu_naive_fp32 --n 1024 --warmup 3 --reps 10` | 2026-12-09 | pod `rspod`: `/workspace/cosmos-exp03/results/e00/nsys/` |
| `e00_gpu_n16384.nsys-rep` (+ `.sqlite`) | same, `--n 16384` | 2026-12-09 | same |
| `e00_gpu_n100000.nsys-rep` (+ `.sqlite`) | same, `--n 100000` | 2026-12-09 | same |

| `e01_n1024.nsys-rep`, `e01_n16384.nsys-rep`, `e01_n100000.nsys-rep` (+ `.sqlite`) | `nsys profile --trace=cuda,osrt -o e01_nN ./build/e01_tiled --mode bench-gpu --configs naive:64,naive:128,naive:256,tiled:64,tiled:128,tiled:256 --n N --warmup 3 --reps 10` | 2026-12-09 | pod `rspod`: `/workspace/cosmos-exp03/results/e01/nsys/` |

| `e02_n1024.nsys-rep`, `e02_n16384.nsys-rep`, `e02_n100000.nsys-rep` (+ `.sqlite`) | `nsys profile --trace=cuda,osrt -o e02_nN ./build/e02_selfcheck --mode bench-gpu --n N --warmup 3 --reps 10 --tag nsys` (12 default configs) | 2026-12-10 | pod `rspod`: `/workspace/cosmos-exp03/results/e02/nsys/` |

| `e04_n1024.nsys-rep`, `e04_n16384.nsys-rep`, `e04_n100000.nsys-rep` (+ `.sqlite`) | `nsys profile --trace=cuda,osrt -o e04_nN ./build/e04_ftz --mode bench-gpu --n N --warmup 3 --reps 10 --tag nsys` (12 default configs) | 2026-12-11 | pod `rspod`: `/workspace/cosmos-exp03/results/e04/nsys/` |

| `e05_n1024.nsys-rep`, `e05_n16384.nsys-rep`, `e05_n100000.nsys-rep` (+ `.sqlite`) | `nsys profile --trace=cuda,osrt -o e05_nN ./build/e05_acc --mode bench-gpu --configs <all 51> --n N --warmup 3 --reps 10 --tag nsys` | 2026-12-11 | pod `rspod`: `/workspace/cosmos-exp03/results/e05/nsys/` |
| `e06_n1024.nsys-rep`, `e06_n16384.nsys-rep`, `e06_n100000.nsys-rep` (+ `.sqlite`) | `nsys profile --trace=cuda,osrt -o e06_nN ./build/e06_coop --mode bench-gpu --configs <all 48> --n N --warmup 3 --reps 10 --tag nsys` | 2026-12-11 | pod `rspod`: `/workspace/cosmos-exp03/results/e06/nsys/` |
| `e07_perf.nsys-rep` (+ `.sqlite`) | `nsys profile --trace=cuda,osrt -o e07_perf ./build/e07_sim --mode perf --ns 1024,100000 --kernels e00,e04,e04d,k8,p32 --steps 1024:500,100000:100` | 2026-12-11 | pod `rspod`: `/workspace/cosmos-exp03/results/e07/nsys/` |

E03 (2026-12-10) produced no profiler reports. Its evidence is `clock64`/`%globaltimer` microbenchmarks; SASS and PTX are in `../results/e03/compiler/`, and the dependency-chain check is in `../results/e03/sass_chain_check.json`.

`nsys stats` CSV exports of these reports are in git at `../results/e00/nsys/`. No Nsight Compute reports exist: counters are unavailable on this pod (`ERR_NVGPUCTRPERM`, not bypassed).

**Archive (E08, 2026-12-11).** All 19 `*.nsys-rep` files listed above (E00–E07) and the full E07 snapshots were copied from the pod to a local archive directory outside the repository with `benchmarks/e08_archive.sh`, and verified against the pod's sha256 (19/19, 302/302): `results/e08/repro/archive_verification.txt`. Nsight Compute was still blocked (`ERR_NVGPUCTRPERM`) at the end of E08 (`results/e08/ncu_check.txt`); no `*.ncu-rep` exists.
