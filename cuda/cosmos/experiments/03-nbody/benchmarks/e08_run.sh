#!/usr/bin/env bash
# Stage E08: external baseline comparison (NVIDIA CUDA Samples nbody) and reproducibility checks.
# Run from the experiment directory after `make -f e08.mk` and `make -f e07.mk`. E08_RESULTS overrides the output dir.
set -euo pipefail
export PATH=$PATH:/usr/local/cuda/bin
R=${E08_RESULTS:-results/e08}
mkdir -p $R/external
BIN=${BIN:-./build/e08_compare}
E07BIN=${E07BIN:-./build/e07_sim}
NS="256 512 1024 2048 4096 8192 16384 32768 65536 100000"
REPEATS=3
SOAK_S=10
FCFG="e00:256,t_e04:64,t_e04:128,t_e04:256,t_e04d:256,t_k8u16:256,ct_p16:256,cn_p32:128,cn_p16:128,cn_p8:64,cn_p32:256,nv:64,nv:128,nv:256,nv_ftz:256"
SCFG="kdk:e00:256,kdk:t_e04:128,kdk:t_e04:256,kdk:t_k8u16:256,kdk:ct_p16:256,kdk:cn_p32:128,kdk:cn_p16:128,kdk:cn_p8:64,kdk:cn_p32:256,kdk:nv:256,nvfused:64,nvfused:128,nvfused:256,nvfusedftz:256"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-13} OMP_PROC_BIND=close OMP_PLACES=cores

rotate() { local a; IFS=, read -ra a <<< "$1"; local k=$2 n=${#a[@]} out="" i; for ((i = 0; i < n; i++)); do out+="${out:+,}${a[$(( (i + k) % n ))]}"; done; echo "$out"; }

{ echo "OMP_NUM_THREADS=$OMP_NUM_THREADS"; echo "force configs=$FCFG"; echo "step configs=$SCFG"
  echo "force: cube seed 42, warmup 5 reps 30 interleaved+rotated per N; plummer seed 1 accuracy only"
  echo "step: plummer seed 1, dt 0.005, 5 rounds per repeat, steps per round clamp(4e11/N^2, 20, 5000)"
  echo "repeats=$REPEATS each after a ${SOAK_S}s soak; config order rotated by 5 per repeat"; } > $R/run_config.txt

nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,pstate,utilization.gpu,clocks_event_reasons.active --format=csv,nounits -lms 100 > $R/telemetry.csv &
TEL=$!
trap 'kill $TEL 2>/dev/null || true' EXIT
{ date -u +%s.%N; date +%z; } > $R/telemetry_t0_unix.txt
sleep 1

echo "== external sample: unmodified build"
bash benchmarks/e08_external.sh build $R/external
echo "== device info, occupancy, padding check"
$BIN --mode deviceinfo --configs $FCFG --out $R/deviceinfo.jsonl
$BIN --mode padcheck --out $R/padcheck.jsonl
echo "== force accuracy on the Plummer input (no timing)"
for n in $NS; do $BIN --mode force --wl plummer --n $n --configs $FCFG --warmup 0 --reps 0 --tag acc --out $R/force_plummer_acc.jsonl; done 2>&1 | tee $R/force_plummer_acc_log.txt

for rep in $(seq 1 $REPEATS); do
  echo "== repeat $rep: soak"
  $BIN --mode soak --sec $SOAK_S
  FC=$(rotate "$FCFG" $((5 * (rep - 1)))); SC=$(rotate "$SCFG" $((5 * (rep - 1))))
  echo "== repeat $rep: force-only sweep"
  for n in $NS; do $BIN --mode force --wl cube --n $n --configs $FC --warmup 5 --reps 30 --tag rep$rep --out $R/force.jsonl; done 2>&1 | tee -a $R/force_log.txt
  echo "== repeat $rep: full-step sweep"
  for n in $NS; do $BIN --mode step --n $n --steppers $SC --rounds 5 --tag rep$rep --out $R/step.jsonl; done 2>&1 | tee -a $R/step_log.txt
  echo "== repeat $rep: unmodified NVIDIA benchmark"
  bash benchmarks/e08_external.sh bench $R/external rep$rep
done

echo "== integrator comparison, N = 16384, seeds 1-3"
for seed in 1 2 3; do
  $BIN --mode evolve --wl plummer --n 16384 --seed $seed --integrators kdk:t_e04:256,kdk:nv:256,nvfused:256 --dts 0.01,0.005,0.0025 \
    --tend 10 --diag-dt 0.2 --out $R/evolve.jsonl
  $BIN --mode evolve --wl collapse --n 16384 --seed $seed --integrators kdk:t_e04:256,kdk:nv:256,nvfused:256 --dts 0.002,0.001,0.0005 \
    --tend 4 --diag-dt 0.1 --out $R/evolve.jsonl
done 2>&1 | tee $R/evolve_log.txt

echo "== momentum source at N = 100000: E07 binary (unchanged), FP64 state"
$E07BIN --mode sweep --wl plummer --n 100000 --seed 1 --kernels e04,k8,p32 --states f64 --dts 0.005 --tend 10 --diag-dt 0.25 \
  --out $R/momentum_f64state_100k.jsonl 2>&1 | tee $R/momentum_log.txt
$E07BIN --mode sweep --wl collapse --n 100000 --seed 1 --kernels e04,k8,p32 --states f64 --dts 0.002 --tend 4 --diag-dt 0.1 \
  --out $R/momentum_f64state_100k.jsonl 2>&1 | tee -a $R/momentum_log.txt

echo "== collapse: bound/unbound split and core recoil"
for seed in 1 2 3; do $BIN --mode ejecta --n 100000 --seed $seed --dt 0.001 --out $R/ejecta.jsonl; done 2>&1 | tee $R/ejecta_log.txt
$BIN --mode ejecta --n 100000 --seed 1 --dt 0.002 --out $R/ejecta.jsonl 2>&1 | tee -a $R/ejecta_log.txt
for seed in 1 2 3; do $BIN --mode ejecta --n 16384 --seed $seed --dt 0.001 --out $R/ejecta.jsonl; done 2>&1 | tee -a $R/ejecta_log.txt

echo "== compute-sanitizer (E08 harness, small sizes)"
{ for tool in memcheck racecheck synccheck initcheck; do
    compute-sanitizer --tool $tool --error-exitcode 9 $BIN --mode force --n 1000 --configs $FCFG --warmup 1 --reps 1 --out /dev/null > $R/sanitizer_force_$tool.txt 2>&1 && echo "$tool force N=1000: exit 0" || echo "$tool force N=1000: exit $?"
  done
  compute-sanitizer --tool memcheck --error-exitcode 9 $BIN --mode step --n 1000 --steppers $SCFG --rounds 1 --steps 3 --out /dev/null > $R/sanitizer_step_memcheck.txt 2>&1 && echo "memcheck step N=1000: exit 0" || echo "memcheck step N=1000: exit $?"
} | tee $R/sanitizer_summary.txt

ncu --version > $R/ncu_check.txt 2>&1 || true
ncu --metrics sm__cycles_elapsed.avg $BIN --mode force --n 1024 --configs nv:256 --warmup 0 --reps 1 --out /dev/null >> $R/ncu_check.txt 2>&1 || true
echo done
