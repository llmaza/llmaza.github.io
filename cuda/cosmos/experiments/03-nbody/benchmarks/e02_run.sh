#!/usr/bin/env bash
# Stage E02: 2x2 self-interaction-check experiment (naive/tiled x check/no-check) at B in {64,128,256}.
# Run from the experiment directory after `make -f e02.mk`. E02_RESULTS overrides the output directory.
set -euo pipefail
export PATH=$PATH:/usr/local/cuda/bin
R=${E02_RESULTS:-results/e02}
mkdir -p $R/nsys
BIN=${BIN:-./build/e02_selfcheck}
NS="256 512 1024 2048 4096 8192 16384 32768 65536 100000"
CFGS="naive:64,naive:128,naive:256,naive_nc:64,naive_nc:128,naive_nc:256,tiled:64,tiled:128,tiled:256,tiled_nc:64,tiled_nc:128,tiled_nc:256"
REPEATS=3
SOAK_S=10
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-13} OMP_PROC_BIND=close OMP_PLACES=cores

bash profiling/collect_environment.sh >/dev/null 2>&1 || true
[ -f results/environment.txt ] && mv results/environment.txt $R/environment.txt 2>/dev/null || true
{ echo "OMP_NUM_THREADS=$OMP_NUM_THREADS OMP_PROC_BIND=$OMP_PROC_BIND OMP_PLACES=$OMP_PLACES"; cat /sys/fs/cgroup/cpu.max 2>/dev/null || true
  echo "configs=$CFGS"; echo "gpu: warmup 5 reps 30 per config, 12 configs interleaved and rotated per N"
  echo "sweep repeats=$REPEATS, each preceded by a ${SOAK_S}s heat soak (naive256, N=100000)"; } > $R/run_config.txt

nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,pstate,utilization.gpu,clocks_event_reasons.active --format=csv,nounits -lms 100 > $R/telemetry.csv &
TEL=$!
trap 'kill $TEL 2>/dev/null || true' EXIT
{ date -u +%s.%N; date +%z; } > $R/telemetry_t0_unix.txt
sleep 1

echo "== device info / occupancy API"
$BIN --mode deviceinfo --configs $CFGS --out $R/deviceinfo.jsonl

echo "== correctness (E00 checks x 12 configs, partial tiles, coincident particles, 2x2 bitwise pairs, FP64 sweep)"
$BIN --mode correctness --configs $CFGS --ns "$(echo $NS | tr ' ' ',')" --out $R/correctness.jsonl 2>&1 | tee $R/correctness_log.txt

for rep in $(seq 1 $REPEATS); do
  echo "== repeat $rep: heat soak"
  $BIN --mode soak --configs naive:256 --n 100000 --seconds $SOAK_S | tee -a $R/soak_log.txt
  echo "== repeat $rep: interleaved sweep"
  for n in $NS; do $BIN --mode bench-gpu --configs $CFGS --n $n --warmup 5 --reps 30 --tag rep$rep --out $R/bench.jsonl; done 2>&1 | tee -a $R/bench_gpu_log.txt
done

echo "== Nsight Systems"
for n in 1024 16384 100000; do
  nsys profile --trace=cuda,osrt --force-overwrite=true -o $R/nsys/e02_n$n \
    $BIN --mode bench-gpu --configs $CFGS --n $n --warmup 3 --reps 10 --tag nsys --out $R/nsys/nsys_runs.jsonl > $R/nsys/e02_n$n.log 2>&1
  nsys stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_api_sum --format csv --output $R/nsys/e02_n$n $R/nsys/e02_n$n.nsys-rep >/dev/null 2>&1 || true
done

echo "== compute-sanitizer (12 configs; N = 257 and 1000 are partial tiles for every block size)"
command -v compute-sanitizer
for tool in racecheck synccheck memcheck initcheck; do
  compute-sanitizer --tool $tool --error-exitcode 9 $BIN --mode correctness --configs $CFGS --ns 257,1000 --out $R/sanitizer_correctness_$tool.jsonl > $R/sanitizer_$tool.txt 2>&1 && echo "$tool: exit 0" || echo "$tool: exit $?"
done | tee $R/sanitizer_summary.txt

echo "Nsight Compute: unavailable (ERR_NVGPUCTRPERM on this pod; not bypassed). No DRAM/L1/L2/shared-memory counter claims are made." > $R/ncu_unavailable.txt
echo done
