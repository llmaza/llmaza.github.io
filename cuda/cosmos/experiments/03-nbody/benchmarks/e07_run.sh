#!/usr/bin/env bash
# Stage E07: GPU-resident KDK leapfrog, numerical conservation and end-to-end performance.
# Run from the experiment directory after `make -f e07.mk`. E07_RESULTS overrides the output directory.
# Conservation runs (sweep mode) record diagnostics and their cost separately from the step loop; performance runs
# (perf mode) contain no diagnostics in the timed loops and are interleaved/rotated over kernels, 3 repeats with soaks.
set -euo pipefail
export PATH=$PATH:/usr/local/cuda/bin
R=${E07_RESULTS:-results/e07}
mkdir -p $R/nsys $R/snapshots
BIN=${BIN:-./build/e07_sim}
REPEATS=3
SOAK_S=10
K5=e00,e04,e04d,k8,p32
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-13} OMP_PROC_BIND=close OMP_PLACES=cores

bash profiling/collect_environment.sh >/dev/null 2>&1 || true
[ -f results/environment.txt ] && mv results/environment.txt $R/environment.txt 2>/dev/null || true
{ echo "OMP_NUM_THREADS=$OMP_NUM_THREADS OMP_PROC_BIND=$OMP_PROC_BIND OMP_PLACES=$OMP_PLACES"; cat /sys/fs/cgroup/cpu.max 2>/dev/null || true
  echo "force kernels: $K5 (+ f64 GPU FP64 control); block size 256; eps = 0.02 (float eps^2 in FP32 kernels)"
  echo "A twobody: states f32,f64; dt = T/32..T/2048; 100 orbits; diag every T/16; CPU FP64 reference"
  echo "B figure8: states f32,f64; dt = T/125..T/2000; 10 periods; diag every T/20; CPU FP64 reference"
  echo "B plummer N=1024 seed 1: states f32,f64; dt = 0.005; t = 4; diag every 0.05; CPU FP64 reference"
  echo "decomposition N=16384 seeds 1,2,3: f32 state {e04,e04d,k8,p32}, f64 state {e04,k8,p32,f64};"
  echo "  plummer dt 0.02,0.01,0.005,0.0025 t=10 diag 0.2; collapse dt 0.004,0.002,0.001,0.0005 t=4 diag 0.1"
  echo "demonstration N=100000 seed 1, f32 state, $K5: plummer dt 0.01,0.005 t=10 diag 0.25; collapse dt 0.002,0.001 t=4 diag 0.1"
  echo "snapshots: e04 collapse dt 0.001 every 0.02; e04 plummer dt 0.005 every 0.1"
  echo "perf: plummer seed 1, N = 1024 (5000 steps), 16384 (2000), 100000 (300), dt 0.005, $K5 rotated per repeat;"
  echo "  $REPEATS repeats, each after a ${SOAK_S}s soak; phase timing over min(steps,300) steps with events between launches"; } > $R/run_config.txt

nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,pstate,utilization.gpu,clocks_event_reasons.active --format=csv,nounits -lms 100 > $R/telemetry.csv &
TEL=$!
trap 'kill $TEL 2>/dev/null || true' EXIT
{ date -u +%s.%N; date +%z; } > $R/telemetry_t0_unix.txt
sleep 1

echo "== device info"
$BIN --mode deviceinfo --out $R/deviceinfo.jsonl

echo "== correctness checks (GPU FP64 vs CPU FP64 force/potential/one step; FP32 kernels vs CPU FP64)"
$BIN --mode check --out $R/check.jsonl 2>&1 | tee $R/check_log.txt

echo "== A: circular two-body orbit"
$BIN --mode sweep --wl twobody --kernels $K5,f64 --states f32,f64 --dts T/32,T/64,T/128,T/256,T/512,T/1024,T/2048 \
  --tend 100T --diag-dt T/16 --cpu-ref 1 --out $R/sweep_twobody.jsonl 2>&1 | tee $R/sweep_log.txt
echo "== B: figure-eight"
$BIN --mode sweep --wl figure8 --kernels $K5,f64 --states f32,f64 --dts T/125,T/250,T/500,T/1000,T/2000 \
  --tend 10T --diag-dt T/20 --cpu-ref 1 --out $R/sweep_figure8.jsonl 2>&1 | tee -a $R/sweep_log.txt
echo "== B: Plummer N=1024 vs CPU FP64"
$BIN --mode sweep --wl plummer --n 1024 --seed 1 --kernels $K5,f64 --states f32,f64 --dts 0.005 \
  --tend 4 --diag-dt 0.05 --cpu-ref 1 --out $R/sweep_plummer1k.jsonl 2>&1 | tee -a $R/sweep_log.txt

echo "== decomposition N=16384"
for seed in 1 2 3; do
  $BIN --mode sweep --wl plummer --n 16384 --seed $seed --kernels e04,e04d,k8,p32 --states f32 --dts 0.02,0.01,0.005,0.0025 \
    --tend 10 --diag-dt 0.2 --out $R/sweep_decomp.jsonl 2>&1 | tee -a $R/sweep_log.txt
  $BIN --mode sweep --wl plummer --n 16384 --seed $seed --kernels e04,k8,p32,f64 --states f64 --dts 0.02,0.01,0.005,0.0025 \
    --tend 10 --diag-dt 0.2 --out $R/sweep_decomp.jsonl 2>&1 | tee -a $R/sweep_log.txt
  $BIN --mode sweep --wl collapse --n 16384 --seed $seed --kernels e04,e04d,k8,p32 --states f32 --dts 0.004,0.002,0.001,0.0005 \
    --tend 4 --diag-dt 0.1 --out $R/sweep_decomp.jsonl 2>&1 | tee -a $R/sweep_log.txt
  $BIN --mode sweep --wl collapse --n 16384 --seed $seed --kernels e04,k8,p32,f64 --states f64 --dts 0.004,0.002,0.001,0.0005 \
    --tend 4 --diag-dt 0.1 --out $R/sweep_decomp.jsonl 2>&1 | tee -a $R/sweep_log.txt
done

echo "== demonstration N=100000"
$BIN --mode sweep --wl collapse --n 100000 --seed 1 --kernels $K5 --states f32 --dts 0.002,0.001 --tend 4 --diag-dt 0.1 \
  --snap-dt 0.02 --snapdir $R/snapshots --snap-kernel e04 --snap-dts 0.001 --out $R/sweep_100k.jsonl 2>&1 | tee -a $R/sweep_log.txt
$BIN --mode sweep --wl plummer --n 100000 --seed 1 --kernels $K5 --states f32 --dts 0.01,0.005 --tend 10 --diag-dt 0.25 \
  --snap-dt 0.1 --snapdir $R/snapshots --snap-kernel e04 --snap-dts 0.005 --out $R/sweep_100k.jsonl 2>&1 | tee -a $R/sweep_log.txt
(cd $R/snapshots && sha256sum *.bin > ../snapshots_sha256.txt)

echo "== performance (no diagnostics in timed loops)"
mkdir -p $R/perf_tmp
for rep in $(seq 0 $((REPEATS - 1))); do
  $BIN --mode soak --sec $SOAK_S
  $BIN --mode perf --ns 1024,16384,100000 --kernels $K5 --rep $rep --snapdir $R/perf_tmp --out $R/perf.jsonl 2>&1 | tee -a $R/perf_log.txt
done

echo "== Nsight Systems (one perf pass, N=100000 and 1024)"
nsys profile --trace=cuda,osrt --force-overwrite=true -o $R/nsys/e07_perf \
  $BIN --mode perf --ns 1024,100000 --kernels $K5 --steps 1024:500,100000:100 --rep 0 --snapdir $R/perf_tmp --out $R/nsys/nsys_perf.jsonl > $R/nsys/e07_perf.log 2>&1
nsys stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_api_sum --format csv --output $R/nsys/e07_perf $R/nsys/e07_perf.nsys-rep >/dev/null 2>&1 || true

echo "== compute-sanitizer (short runs: every kernel, both state precisions, diagnostics, snapshots)"
{ for tool in racecheck synccheck memcheck initcheck; do
    compute-sanitizer --tool $tool --error-exitcode 9 $BIN --mode sweep --wl plummer --n 1000 --kernels $K5,f64 --states f32,f64 \
      --dts 0.01 --tend 0.05 --diag-dt 0.05 --snap-dt 0.05 --snapdir $R/perf_tmp --snap-kernel e04 --out /dev/null > $R/sanitizer_$tool.txt 2>&1 \
      && echo "$tool: exit 0" || echo "$tool: exit $?"
  done
  compute-sanitizer --tool memcheck --error-exitcode 9 $BIN --mode check --out /dev/null > $R/sanitizer_memcheck_check.txt 2>&1 \
    && echo "memcheck check-mode: exit 0" || echo "memcheck check-mode: exit $?"
} | tee $R/sanitizer_summary.txt

echo "Nsight Compute: unavailable (ERR_NVGPUCTRPERM on this pod; not bypassed). No measured stall-reason or cache claims are made." > $R/ncu_unavailable.txt
echo done
