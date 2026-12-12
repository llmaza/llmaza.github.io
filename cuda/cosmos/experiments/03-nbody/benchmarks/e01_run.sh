#!/usr/bin/env bash
# Stage E01: shared-memory tiling vs naive controls. Run from the experiment directory after `make -f e01.mk`.
# E01_RESULTS overrides the output directory (on the pod: /workspace/..., because /workspace cannot execute binaries).
set -euo pipefail
# compute-sanitizer lives in /usr/local/cuda/bin, which a detached (nohup/setsid) shell on the pod does not have on PATH.
# The first E01 run lacked this line, so its sanitizer step failed with exit 127 and was re-run (see EXPERIMENT.md).
export PATH=$PATH:/usr/local/cuda/bin
R=${E01_RESULTS:-results/e01}
mkdir -p $R/nsys
BIN=${BIN:-./build/e01_tiled}
NS="256 512 1024 2048 4096 8192 16384 32768 65536 100000"
CFGS="naive:64,naive:128,naive:256,tiled:64,tiled:128,tiled:256"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-13} OMP_PROC_BIND=close OMP_PLACES=cores

bash profiling/collect_environment.sh >/dev/null 2>&1 || true
[ -f results/environment.txt ] && mv results/environment.txt $R/environment.txt 2>/dev/null || true
{ echo "OMP_NUM_THREADS=$OMP_NUM_THREADS OMP_PROC_BIND=$OMP_PROC_BIND OMP_PLACES=$OMP_PLACES"; cat /sys/fs/cgroup/cpu.max 2>/dev/null || true;
  echo "configs=$CFGS"; echo "gpu: warmup 5 reps 30 per config, interleaved, rotated"; } > $R/run_config.txt

nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,pstate,utilization.gpu,clocks_event_reasons.active --format=csv,nounits -lms 100 > $R/telemetry.csv &
TEL=$!
trap 'kill $TEL 2>/dev/null || true' EXIT
{ date -u +%s.%N; date +%z; } > $R/telemetry_t0_unix.txt
sleep 1

echo "== device info / occupancy API"
$BIN --mode deviceinfo --configs $CFGS --out $R/deviceinfo.jsonl

echo "== correctness (E00 checks for every config, partial tiles, error sweep)"
$BIN --mode correctness --configs $CFGS --ns "$(echo $NS | tr ' ' ',')" --out $R/correctness.jsonl 2>&1 | tee $R/correctness_log.txt

echo "== interleaved GPU sweep"
for n in $NS; do $BIN --mode bench-gpu --configs $CFGS --n $n --warmup 5 --reps 30 --out $R/bench.jsonl; sleep 0.5; done 2>&1 | tee $R/bench_gpu_log.txt

echo "== Nsight Systems"
for n in 1024 16384 100000; do
  nsys profile --trace=cuda,osrt --force-overwrite=true -o $R/nsys/e01_n$n \
    $BIN --mode bench-gpu --configs $CFGS --n $n --warmup 3 --reps 10 --out $R/nsys/nsys_runs.jsonl > $R/nsys/e01_n$n.log 2>&1
  nsys stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_api_sum --format csv --output $R/nsys/e01_n$n $R/nsys/e01_n$n.nsys-rep >/dev/null 2>&1 || true
done

echo "== compute-sanitizer (all configs; N = 257 and 1000 are partial tiles for every block size)"
for tool in racecheck synccheck memcheck initcheck; do
  compute-sanitizer --tool $tool --error-exitcode 9 $BIN --mode correctness --configs $CFGS --ns 257,1000 --out $R/sanitizer_correctness_$tool.jsonl > $R/sanitizer_$tool.txt 2>&1 && echo "$tool: exit 0" || echo "$tool: exit $?"
done | tee $R/sanitizer_summary.txt

echo "Nsight Compute: unavailable (ERR_NVGPUCTRPERM on this pod; not bypassed). No DRAM/L1/L2 counter claims are made." > $R/ncu_unavailable.txt
echo done
