#!/usr/bin/env bash
# Stage E04: FTZ 2x2 (naive/tiled, both branchless, x default FTZ / -ftz=true) at B in {64,128,256}.
# Run from the experiment directory after `make -f e04.mk`. E04_RESULTS overrides the output directory.
set -euo pipefail
export PATH=$PATH:/usr/local/cuda/bin
R=${E04_RESULTS:-results/e04}
mkdir -p $R/nsys
BIN=${BIN:-./build/e04_ftz}
NS="256 512 1024 2048 4096 8192 16384 32768 65536 100000"
CFGS="naive_nc:64,naive_nc:128,naive_nc:256,naive_nc_ftz:64,naive_nc_ftz:128,naive_nc_ftz:256,tiled_nc:64,tiled_nc:128,tiled_nc:256,tiled_nc_ftz:64,tiled_nc_ftz:128,tiled_nc_ftz:256"
REPEATS=3
# Resume switches (used once, after the rotate() bug): START_REP, SKIP_SETUP=1 (skip deviceinfo/correctness/diagnostics),
# SKIP_SWEEP_REP=<rep whose interleaved sweep already exists>, TEL=<telemetry file name>.
START_REP=${START_REP:-1}
SKIP_SETUP=${SKIP_SETUP:-0}
SKIP_SWEEP_REP=${SKIP_SWEEP_REP:-0}
TELF=${TEL:-telemetry.csv}
SOAK_S=10
SUSTAIN_S=3
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-13} OMP_PROC_BIND=close OMP_PLACES=cores

[ "$SKIP_SETUP" = 1 ] || bash profiling/collect_environment.sh >/dev/null 2>&1 || true
[ -f results/environment.txt ] && mv results/environment.txt $R/environment.txt 2>/dev/null || true
{ echo "OMP_NUM_THREADS=$OMP_NUM_THREADS OMP_PROC_BIND=$OMP_PROC_BIND OMP_PLACES=$OMP_PLACES"; cat /sys/fs/cgroup/cpu.max 2>/dev/null || true
  echo "configs=$CFGS"; echo "gpu: warmup 5 reps 30 per config, 12 configs interleaved and rotated per N (same protocol as E02)"
  echo "sweep repeats=$REPEATS, each preceded by a ${SOAK_S}s heat soak (naive_nc256, N=100000)"
  echo "sustained windows: ${SUSTAIN_S}s per config at N=100000 and N=16384, config order rotated by 3 per repeat"
  echo "START_REP=$START_REP SKIP_SETUP=$SKIP_SETUP SKIP_SWEEP_REP=$SKIP_SWEEP_REP TEL=$TELF"; } >> $R/run_config.txt

nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,pstate,utilization.gpu,clocks_event_reasons.active --format=csv,nounits -lms 100 > $R/$TELF &
TEL=$!
trap 'kill $TEL 2>/dev/null || true' EXIT
{ date -u +%s.%N; date +%z; } > $R/${TELF%.csv}_t0_unix.txt
sleep 1

if [ "$SKIP_SETUP" != 1 ]; then
echo "== device info / occupancy API"
$BIN --mode deviceinfo --configs $CFGS --out $R/deviceinfo.jsonl

echo "== correctness (E02 checks x 12 configs, partial tiles, coincident particles, 2x2 bitwise pairs, FP64 sweep)"
$BIN --mode correctness --configs $CFGS --ns "$(echo $NS | tr ' ' ',')" --out $R/correctness.jsonl 2>&1 | tee $R/correctness_log.txt

echo "== diagnostic workloads (subnormal values placed where FTZ acts)"
$BIN --mode diagnostics --configs $CFGS --out $R/diagnostics.jsonl 2>&1 | tee $R/diagnostics_log.txt
fi

# rotate K: the config list rotated left by K positions (comma-separated). (The first version set IFS=, around the
# seq loop, which broke it; the run of 2026-12-11 stopped there after the repeat-1 sweep and was resumed, see below.)
rotate() { local a; IFS=, read -ra a <<< "$CFGS"; local k=$1 n=${#a[@]} out="" i; for ((i = 0; i < n; i++)); do out+="${out:+,}${a[$(( (i + k) % n ))]}"; done; echo "$out"; }

for rep in $(seq $START_REP $REPEATS); do
  echo "== repeat $rep: heat soak"
  $BIN --mode soak --configs naive_nc:256 --n 100000 --seconds $SOAK_S | tee -a $R/soak_log.txt
  echo "== repeat $rep: interleaved sweep"
  [ "$rep" = "$SKIP_SWEEP_REP" ] && echo "(sweep for rep$rep already recorded; skipped)" || for n in $NS; do $BIN --mode bench-gpu --configs $CFGS --n $n --warmup 5 --reps 30 --tag rep$rep --out $R/bench.jsonl; done 2>&1 | tee -a $R/bench_gpu_log.txt
  echo "== repeat $rep: sustained single-config windows (power / clock attribution)"
  RC=$(rotate $((3 * (rep - 1))))
  for n in 100000 16384; do $BIN --mode sustain --configs $RC --n $n --seconds $SUSTAIN_S --tag rep$rep --out $R/sustain.jsonl; done 2>&1 | tee -a $R/sustain_log.txt
done

echo "== Nsight Systems"
for n in 1024 16384 100000; do
  nsys profile --trace=cuda,osrt --force-overwrite=true -o $R/nsys/e04_n$n \
    $BIN --mode bench-gpu --configs $CFGS --n $n --warmup 3 --reps 10 --tag nsys --out $R/nsys/nsys_runs.jsonl > $R/nsys/e04_n$n.log 2>&1
  nsys stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_api_sum --format csv --output $R/nsys/e04_n$n $R/nsys/e04_n$n.nsys-rep >/dev/null 2>&1 || true
done

echo "== compute-sanitizer (12 configs; N = 257 and 1000 are partial tiles for every block size; plus diagnostics under memcheck)"
command -v compute-sanitizer
{ for tool in racecheck synccheck memcheck initcheck; do
    compute-sanitizer --tool $tool --error-exitcode 9 $BIN --mode correctness --configs $CFGS --ns 257,1000 --out $R/sanitizer_correctness_$tool.jsonl > $R/sanitizer_$tool.txt 2>&1 && echo "$tool: exit 0" || echo "$tool: exit $?"
  done
  compute-sanitizer --tool memcheck --error-exitcode 9 $BIN --mode diagnostics --configs $CFGS --out $R/sanitizer_diagnostics_scratch.jsonl > $R/sanitizer_memcheck_diagnostics.txt 2>&1 && echo "memcheck diagnostics: exit 0" || echo "memcheck diagnostics: exit $?"
  rm -f $R/sanitizer_diagnostics_scratch.jsonl; } | tee $R/sanitizer_summary.txt

echo "Nsight Compute: unavailable (ERR_NVGPUCTRPERM on this pod; not bypassed). No stall-reason or pipe-utilization claims are made." > $R/ncu_unavailable.txt
echo done
