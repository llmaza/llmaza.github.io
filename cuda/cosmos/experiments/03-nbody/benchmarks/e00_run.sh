#!/usr/bin/env bash
# Stage E00: correctness, sweep, telemetry, Nsight Systems traces. Run from the experiment directory.
# Usage: bash benchmarks/e00_run.sh            (expects build/e00_baseline from `make -f e00.mk`)
# E00_RESULTS overrides the output directory. On the pod the code runs from a local copy on container
# disk (the /workspace network volume does not allow executing binaries) and E00_RESULTS points at /workspace.
set -euo pipefail
R=${E00_RESULTS:-results/e00}
mkdir -p $R/nsys
BIN=${BIN:-./build/e00_baseline}
NS="256 512 1024 2048 4096 8192 16384 32768 65536 100000"
# CPU quota on the pod is 13.6 cores (cgroup cpu.max), not nproc=64; use 13 OpenMP threads.
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-13} OMP_PROC_BIND=close OMP_PLACES=cores
GPU_WARMUP=5; GPU_REPS=30

bash profiling/collect_environment.sh >/dev/null 2>&1 || true
[ -f results/environment.txt ] && mv results/environment.txt $R/environment.txt
echo "OMP_NUM_THREADS=$OMP_NUM_THREADS OMP_PROC_BIND=$OMP_PROC_BIND OMP_PLACES=$OMP_PLACES" > $R/run_config.txt
cat /sys/fs/cgroup/cpu.max >> $R/run_config.txt 2>/dev/null || true

# GPU telemetry sampled every 100 ms for the whole run
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,pstate,utilization.gpu,clocks_event_reasons.active --format=csv,nounits -lms 100 > $R/telemetry.csv &
TEL=$!
trap 'kill $TEL 2>/dev/null || true' EXIT
sleep 1

echo "== correctness"
$BIN --mode correctness --ns "$(echo $NS | tr ' ' ',')" --out $R/correctness.jsonl 2>&1 | tee $R/correctness_log.txt

echo "== starter test suite (src/nbody.cu, unchanged)"
make ARCH=sm_120 >/dev/null && ./build/nbody --mode test 2>&1 | tee $R/starter_make_test.txt

echo "== GPU sweep"
for n in $NS; do $BIN --mode bench --impl gpu_naive_fp32 --n $n --warmup $GPU_WARMUP --reps $GPU_REPS --out $R/bench.jsonl; done 2>&1 | tee $R/bench_gpu_log.txt

echo "== CPU sweep"
: > $R/skipped.csv; echo "impl,n,reason" >> $R/skipped.csv
for n in $NS; do
  if [ $n -le 4096 ]; then W=1; K=5; elif [ $n -le 16384 ]; then W=1; K=3; else W=0; K=0; fi
  for impl in cpu_fp64_scalar cpu_fp32_scalar; do
    if [ $K -gt 0 ]; then $BIN --mode bench --impl $impl --n $n --warmup $W --reps $K --out $R/bench.jsonl
    else echo "$impl,$n,single-core O(N^2) run skipped for N > 16384 (cost)" >> $R/skipped.csv; fi
  done
  if [ $n -le 16384 ]; then OW=1; OK=7; else OW=1; OK=5; fi
  $BIN --mode bench --impl cpu_fp32_omp --n $n --warmup $OW --reps $OK --out $R/bench.jsonl
done 2>&1 | tee $R/bench_cpu_log.txt

echo "== Nsight Systems: small / medium / large"
for n in 1024 16384 100000; do
  nsys profile --trace=cuda,osrt --force-overwrite=true -o $R/nsys/e00_gpu_n$n \
    $BIN --mode bench --impl gpu_naive_fp32 --n $n --warmup 3 --reps 10 --out $R/nsys/nsys_runs.jsonl > $R/nsys/e00_gpu_n$n.log 2>&1
  nsys stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_api_sum --format csv --output $R/nsys/e00_gpu_n$n $R/nsys/e00_gpu_n$n.nsys-rep >/dev/null 2>&1 || true
done

echo "== compute-sanitizer (small N)"
for tool in memcheck initcheck racecheck synccheck; do
  compute-sanitizer --tool $tool --error-exitcode 9 $BIN --mode correctness --ns 256,1024 --out $R/sanitizer_correctness_$tool.jsonl > $R/sanitizer_$tool.txt 2>&1 && echo "$tool: exit 0" || echo "$tool: exit $?"
done | tee $R/sanitizer_summary.txt

echo "Nsight Compute: unavailable (ERR_NVGPUCTRPERM on this pod; not bypassed). See profiling/toolchain_check_2026-12-09.md" > $R/ncu_unavailable.txt
echo done
