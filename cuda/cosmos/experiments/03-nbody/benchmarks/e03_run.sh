#!/usr/bin/env bash
# Stage E03: memory-latency / ILP / TLP microbenchmarks (single SM, clock64 + globaltimer).
# Run from the experiment directory after `make -f e03.mk`. E03_RESULTS overrides the output directory.
set -euo pipefail
export PATH=$PATH:/usr/local/cuda/bin
R=${E03_RESULTS:-results/e03}
mkdir -p $R
BIN=${BIN:-./build/e03_microbench}
REPEATS=${REPEATS:-3}
SIZES="4K,8K,16K,24K,32K,48K,64K,96K,128K,192K,256K,384K,512K,768K,1M,2M,4M,8M,16M,24M,32M,40M,48M,56M,64M,80M,96M,128M,256M,512M"
SEQ_SIZES="16K,128K,1M,8M,32M,128M,512M"
P64_SIZES="1M,4M,16M,64M,128M,256M,512M"
P2M_SIZES="4M,16M,64M,128M,256M,512M"
OP_SIZES="16K,256K,4M,32M,256M"

bash profiling/collect_environment.sh >/dev/null 2>&1 || true
[ -f results/environment.txt ] && mv results/environment.txt $R/environment.txt 2>/dev/null || true
{ echo "repeats=$REPEATS (whole suite, in order: control, shared, sweeps, cache ops, ilp, tlp, stream)"
  echo "sizes(random, default+nc)=$SIZES"; echo "seq=$SEQ_SIZES page64k=$P64_SIZES page2m=$P2M_SIZES ops=$OP_SIZES"
  echo "clock locking: not attempted (no nvidia-smi -lgc on a shared pod); SM MHz derived per sample from clock64/globaltimer and telemetry"; } > $R/run_config.txt

nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,pstate,utilization.gpu,clocks_event_reasons.active --format=csv,nounits -lms 100 > $R/telemetry.csv &
TEL=$!
trap 'kill $TEL 2>/dev/null || true' EXIT
{ date -u +%s.%N; date +%z; } > $R/telemetry_t0_unix.txt
sleep 1

$BIN --mode deviceinfo --out $R/deviceinfo.jsonl
for rep in $(seq 1 $REPEATS); do
  T="--tag rep$rep"
  echo "== rep $rep: control $(date -u +%T)"
  $BIN --mode control --launches 3 $T --out $R/control.jsonl
  echo "== rep $rep: shared"
  $BIN --mode shared --launches 3 $T --out $R/shared.jsonl
  echo "== rep $rep: random sweep, default + nc, 1 thread $(date -u +%T)"
  $BIN --mode sweep --pattern random --ops 0,6 --sizes $SIZES --launches 3 $T --out $R/sweep.jsonl
  echo "== rep $rep: random sweep, warp broadcast (32 lanes, same address)"
  $BIN --mode sweep --pattern random --ops 0,6 --sizes $OP_SIZES --launches 3 --threads 32 $T --out $R/sweep.jsonl
  echo "== rep $rep: seq / page64k / page2m $(date -u +%T)"
  $BIN --mode sweep --pattern seq --ops 0 --sizes $SEQ_SIZES --launches 3 $T --out $R/sweep.jsonl
  $BIN --mode sweep --pattern page64k --ops 0 --sizes $P64_SIZES --launches 3 $T --out $R/sweep.jsonl
  $BIN --mode sweep --pattern page2m --ops 0 --sizes $P2M_SIZES --launches 3 $T --out $R/sweep.jsonl
  echo "== rep $rep: cache operators $(date -u +%T)"
  $BIN --mode sweep --pattern random --ops 1,2,3,4,5 --sizes $OP_SIZES --launches 3 $T --out $R/sweep.jsonl
  echo "== rep $rep: ILP $(date -u +%T)"
  $BIN --mode ilp --sizes 16K,4M,256M --launches 3 $T --out $R/ilp.jsonl
  echo "== rep $rep: TLP $(date -u +%T)"
  $BIN --mode tlp --sizes 16K,8M,256M --warps 1,2,4,8,16,32 --launches 3 $T --out $R/tlp.jsonl
  echo "== rep $rep: N-body-like stream $(date -u +%T)"
  $BIN --mode stream --ns 1024,8192,16384,100000 --launches 7 $T --out $R/stream.jsonl
done 2>&1 | tee $R/run_log.txt

echo "== compute-sanitizer memcheck (small configurations)"
{ compute-sanitizer --tool memcheck --error-exitcode 9 $BIN --mode shared --launches 1 --out $R/sanitizer_scratch.jsonl > $R/sanitizer_memcheck_shared.txt 2>&1 && echo "shared: exit 0" || echo "shared: exit $?"
  compute-sanitizer --tool memcheck --error-exitcode 9 $BIN --mode sweep --pattern random --ops 0,6 --sizes 16K,1M --launches 1 --out $R/sanitizer_scratch.jsonl > $R/sanitizer_memcheck_sweep.txt 2>&1 && echo "sweep: exit 0" || echo "sweep: exit $?"
  compute-sanitizer --tool memcheck --error-exitcode 9 $BIN --mode stream --ns 1024 --launches 1 --out $R/sanitizer_scratch.jsonl > $R/sanitizer_memcheck_stream.txt 2>&1 && echo "stream: exit 0" || echo "stream: exit $?"
  compute-sanitizer --tool racecheck --error-exitcode 9 $BIN --mode tlp --sizes 16K --warps 4 --launches 1 --out $R/sanitizer_scratch.jsonl > $R/sanitizer_racecheck_tlp.txt 2>&1 && echo "tlp racecheck: exit 0" || echo "tlp racecheck: exit $?"
} | tee $R/sanitizer_summary.txt
rm -f $R/sanitizer_scratch.jsonl
echo "Nsight Compute: unavailable (ERR_NVGPUCTRPERM on this pod; not bypassed). No cache hit-rate counters exist for E03." > $R/ncu_unavailable.txt
echo done
