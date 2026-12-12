#!/usr/bin/env bash
# Stage E00 replicate GPU sweep, added after the first run (e00_run.sh) because its bench timestamps were
# serialized with 9 significant digits (10 s resolution), which made per-N telemetry alignment impossible.
# Same protocol as e00_run.sh (warmup 5, reps 30, block 256), plus one sustained N=100000 window (reps 300)
# so the 100 ms nvidia-smi sampling sees enough samples under load.
# Usage: bash benchmarks/e00_replicate_gpu.sh   (E00_RESULTS overrides the output directory)
set -euo pipefail
R=${E00_RESULTS:-results/e00}/replicate_gpu
mkdir -p $R
BIN=${BIN:-./build/e00_baseline}
NS="256 512 1024 2048 4096 8192 16384 32768 65536 100000"
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,pstate,utilization.gpu,clocks_event_reasons.active --format=csv,nounits -lms 100 > $R/telemetry.csv &
TEL=$!
trap 'kill $TEL 2>/dev/null || true' EXIT
date -u +%s.%N > $R/telemetry_t0_unix.txt   # nvidia-smi timestamps are local time; this anchors them
date +%z >> $R/telemetry_t0_unix.txt
sleep 1
for n in $NS; do $BIN --mode bench --impl gpu_naive_fp32 --n $n --warmup 5 --reps 30 --out $R/bench.jsonl; sleep 0.5; done 2>&1 | tee $R/bench_gpu_log.txt
$BIN --mode bench --impl gpu_naive_fp32 --n 100000 --warmup 5 --reps 300 --out $R/sustained_n100000.jsonl 2>&1 | tee -a $R/bench_gpu_log.txt
sleep 1
echo done
