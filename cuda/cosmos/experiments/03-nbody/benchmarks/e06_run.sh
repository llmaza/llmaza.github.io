#!/usr/bin/env bash
# Stage E06: cooperative force calculation (P threads per target). 12 cooperative kernels x B in {64,128,256} plus the
# E04/E05 controls = 48 configurations (the binary's default list), interleaved and rotated per N (E04/E05 protocol).
# Run from the experiment directory after `make -f e06.mk`. E06_RESULTS overrides the output directory.
set -euo pipefail
export PATH=$PATH:/usr/local/cuda/bin
R=${E06_RESULTS:-results/e06}
mkdir -p $R/nsys
BIN=${BIN:-./build/e06_coop}
NS="256 512 1024 2048 4096 8192 16384 32768 65536 100000"
REPEATS=3
SOAK_S=10
SUSTAIN_S=3
# sustained-window subset (power / clock / interactions per cycle), B = 256
SUS="t_e04:256,t_k8u16:256,ct_p1:256,ct_p8:256,ct_p32:256,cn_p1:256,cn_p8:256,cn_p16:256,cn_p32:256"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-13} OMP_PROC_BIND=close OMP_PLACES=cores

bash profiling/collect_environment.sh >/dev/null 2>&1 || true
[ -f results/environment.txt ] && mv results/environment.txt $R/environment.txt 2>/dev/null || true
CFGS=$($BIN --mode list | tr '\n' ',' | sed 's/,$//; s/_b\([0-9]*\)/:\1/g')
{ echo "OMP_NUM_THREADS=$OMP_NUM_THREADS OMP_PROC_BIND=$OMP_PROC_BIND OMP_PLACES=$OMP_PLACES"; cat /sys/fs/cgroup/cpu.max 2>/dev/null || true
  echo "configs=$CFGS"; echo "gpu: warmup 5 reps 30 per config, 48 configs interleaved and rotated per N (E02/E04/E05 protocol)"
  echo "sweep repeats=$REPEATS, each preceded by a ${SOAK_S}s heat soak (t_e04:256, N=100000)"
  echo "sustained windows: ${SUSTAIN_S}s per config at N=100000, 16384 and 2048, subset $SUS, order rotated by 3 per repeat"; } > $R/run_config.txt

nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,pstate,utilization.gpu,clocks_event_reasons.active --format=csv,nounits -lms 100 > $R/telemetry.csv &
TEL=$!
trap 'kill $TEL 2>/dev/null || true' EXIT
{ date -u +%s.%N; date +%z; } > $R/telemetry_t0_unix.txt
sleep 1

echo "== device info / occupancy API"
$BIN --mode deviceinfo --configs $CFGS --out $R/deviceinfo.jsonl > /dev/null

echo "== correctness (E00 analytic checks x 48 configs, partial groups/tiles/remainders, coincident particles, within-K bitwise groups, FP64 sweep with condition numbers, CPU K-lane diagnostics up to K = 32)"
$BIN --mode correctness --configs $CFGS --ns "$(echo $NS | tr ' ' ',')" --out $R/correctness.jsonl 2>&1 | tee $R/correctness_log.txt

echo "== challenge inputs (lattice, shell + interior, Plummer, two clusters, inversion-symmetric)"
$BIN --mode challenge --configs $CFGS --out $R/challenge.jsonl 2>&1 | tee $R/challenge_log.txt

# rotate LIST K: the comma-separated LIST rotated left by K positions
rotate() { local a; IFS=, read -ra a <<< "$1"; local k=$2 n=${#a[@]} out="" i; for ((i = 0; i < n; i++)); do out+="${out:+,}${a[$(( (i + k) % n ))]}"; done; echo "$out"; }

for rep in $(seq 1 $REPEATS); do
  echo "== repeat $rep: heat soak"
  $BIN --mode soak --configs t_e04:256 --n 100000 --seconds $SOAK_S | tee -a $R/soak_log.txt
  echo "== repeat $rep: interleaved sweep"
  for n in $NS; do $BIN --mode bench-gpu --configs $CFGS --n $n --warmup 5 --reps 30 --tag rep$rep --out $R/bench.jsonl; done 2>&1 | tee -a $R/bench_gpu_log.txt
  echo "== repeat $rep: sustained single-config windows"
  RC=$(rotate "$SUS" $((3 * (rep - 1))))
  for n in 100000 16384 2048; do $BIN --mode sustain --configs $RC --n $n --seconds $SUSTAIN_S --tag rep$rep --out $R/sustain.jsonl; done 2>&1 | tee -a $R/sustain_log.txt
done

echo "== Nsight Systems"
for n in 1024 16384 100000; do
  nsys profile --trace=cuda,osrt --force-overwrite=true -o $R/nsys/e06_n$n \
    $BIN --mode bench-gpu --configs $CFGS --n $n --warmup 3 --reps 10 --tag nsys --out $R/nsys/nsys_runs.jsonl > $R/nsys/e06_n$n.log 2>&1
  nsys stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_api_sum --format csv --output $R/nsys/e06_n$n $R/nsys/e06_n$n.nsys-rep >/dev/null 2>&1 || true
done

echo "== compute-sanitizer (48 configs; N = 257 and 1000 leave partial groups, warps, tiles and unroll remainders for every P and block size)"
{ for tool in racecheck synccheck memcheck initcheck; do
    compute-sanitizer --tool $tool --error-exitcode 9 $BIN --mode correctness --configs $CFGS --ns 257,1000 --out $R/sanitizer_correctness_$tool.jsonl > $R/sanitizer_$tool.txt 2>&1 && echo "$tool: exit 0" || echo "$tool: exit $?"
  done
  # challenge inputs under memcheck; the JSON output is not kept (it duplicates challenge.jsonl)
  compute-sanitizer --tool memcheck --error-exitcode 9 $BIN --mode challenge --configs $CFGS --out /dev/null > $R/sanitizer_memcheck_challenge.txt 2>&1 && echo "memcheck challenge: exit 0" || echo "memcheck challenge: exit $?"
} | tee $R/sanitizer_summary.txt

echo "Nsight Compute: unavailable (ERR_NVGPUCTRPERM on this pod; not bypassed). No measured stall-reason or pipe-utilization claims are made." > $R/ncu_unavailable.txt
echo done
