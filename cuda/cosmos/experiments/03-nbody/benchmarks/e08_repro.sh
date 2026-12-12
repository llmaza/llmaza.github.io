#!/usr/bin/env bash
# Stage E08 reproducibility check of E07: clean rebuild in a fresh directory with the documented commands
# (EXPERIMENT.md §12, Stage E07), then re-run a subset of benchmarks/e07_run.sh and compare with the stored results.
# Usage (from the experiment directory): bash benchmarks/e08_repro.sh WORKDIR OUTDIR
#   WORKDIR  fresh directory; the sources are copied there (src, *.mk, Makefile, benchmarks) and built from scratch
#   OUTDIR   where the comparison report goes (results/e08/repro)
#   REF      stored E07 results to compare with (default: ./results/e07; on the pod /workspace/cosmos-exp03/results/e07)
#   COMPARE_ONLY=1  skip the build and runs; compare an existing WORKDIR with REF
set -euo pipefail
export PATH=$PATH:/usr/local/cuda/bin
W=$1; OUT=$2; REF=${REF:-$(pwd)/results/e07}
if [ "${COMPARE_ONLY:-0}" != 1 ]; then
[ -e "$W" ] && { echo "WORKDIR must not exist"; exit 1; }
mkdir -p "$W" "$OUT"
cp -r src benchmarks e07.mk Makefile "$W"/
cd "$W"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-13} OMP_PROC_BIND=close OMP_PLACES=cores
make -f e07.mk OUT=results/e07/compiler > "$OUT/build_log.txt" 2>&1
sha256sum build/e07_sim > "$OUT/binary_sha256.txt"
R=results/e07; mkdir -p $R/snapshots
BIN=./build/e07_sim
K5=e00,e04,e04d,k8,p32
# commands copied from benchmarks/e07_run.sh (same arguments; the 100k run restricted to the snapshot configuration)
$BIN --mode check --out $R/check.jsonl > $R/check_log.txt 2>&1
$BIN --mode sweep --wl plummer --n 1024 --seed 1 --kernels $K5,f64 --states f32,f64 --dts 0.005 \
  --tend 4 --diag-dt 0.05 --cpu-ref 1 --out $R/sweep_plummer1k.jsonl 2>> $R/sweep_log.txt
$BIN --mode sweep --wl collapse --n 16384 --seed 1 --kernels e04,e04d,k8,p32 --states f32 --dts 0.004,0.002,0.001,0.0005 \
  --tend 4 --diag-dt 0.1 --out $R/sweep_decomp.jsonl 2>> $R/sweep_log.txt
$BIN --mode sweep --wl collapse --n 100000 --seed 1 --kernels e04 --states f32 --dts 0.001 --tend 4 --diag-dt 0.1 \
  --snap-dt 0.02 --snapdir $R/snapshots --snap-kernel e04 --snap-dts 0.001 --out $R/sweep_100k.jsonl 2>> $R/sweep_log.txt
(cd $R/snapshots && sha256sum *.bin > ../snapshots_sha256.txt)
$BIN --mode soak --sec 10
$BIN --mode perf --ns 1024,16384,100000 --kernels $K5 --rep 0 --snapdir /tmp --out $R/perf.jsonl 2>> $R/perf_log.txt
cd - > /dev/null
fi
cd "$W"; R=results/e07
python3 - "$REF" "$R" "$OUT" <<'EOF'
import json, sys, statistics as st
ref, new, out = sys.argv[1:4]
def load(p):
    return [json.loads(l) for l in open(p)]
rep = []
def key(d): return (d.get('wl'), d.get('n'), d.get('seed'), d.get('kernel'), d.get('state'), d.get('dt_label'), d.get('step'))
def cmp_hashes(name, fn, filt=lambda d: True):
    r = {key(d): d['hash'] for d in load(f'{ref}/{fn}') if d.get('type') == 'diag' and 'hash' in d and filt(d)}
    m = {key(d): d['hash'] for d in load(f'{new}/{fn}') if d.get('type') == 'diag' and 'hash' in d}
    common = [k for k in m if k in r]
    same = sum(r[k] == m[k] for k in common)
    rep.append(f'{name}: {same}/{len(common)} state hashes identical (reference has {len(r)} matching records, rerun {len(m)})')
cmp_hashes('plummer N=1024 sweep (incl. CPU FP64 reference)', 'sweep_plummer1k.jsonl')
cmp_hashes('collapse N=16384 seed 1 FP32 decomposition', 'sweep_decomp.jsonl', lambda d: d['wl'] == 'collapse' and d['seed'] == 1 and d['state'] == 'f32')
cmp_hashes('collapse N=100000 e04 dt 0.001', 'sweep_100k.jsonl', lambda d: d['wl'] == 'collapse' and d['kernel'] == 'e04' and d['dt_label'] == '0.001')
# non-hash diag fields: E, P must also be identical (deterministic)
r = {key(d): d for d in load(f'{ref}/sweep_plummer1k.jsonl') if d.get('type') == 'diag'}
diff = [k for k, d in ((key(d), d) for d in load(f'{new}/sweep_plummer1k.jsonl') if d.get('type') == 'diag') if k in r and (r[k]['E'] != d['E'] or r[k].get('dx_rms_rel') != d.get('dx_rms_rel'))]
rep.append(f'plummer N=1024: diag records with a different E or dx_rms_rel: {len(diff)}')
# snapshots
rs = dict(l.split()[::-1] for l in open(f'{ref}/snapshots_sha256.txt'))
ns = dict(l.split()[::-1] for l in open(f'{new}/snapshots_sha256.txt'))
coll = [k for k in rs if k.startswith('collapse_')]
rep.append(f'collapse snapshots: {sum(rs[k] == ns.get(k) for k in coll)}/{len(coll)} sha256 identical (rerun wrote {len(ns)})')
# check mode: compare pass/fail and values, excluding timing fields
rc, nc = load(f'{ref}/check.jsonl'), load(f'{new}/check.jsonl')
def strip(d): return {k: v for k, v in d.items() if 'time' not in k and 'wall' not in k and k not in ('unix',)}
rep.append(f'check records: {len(nc)} rerun vs {len(rc)} reference; identical after removing timing fields: {sum(strip(a) == strip(b) for a, b in zip(rc, nc))}')
passes = [d.get('pass') for d in nc if 'pass' in d]
rep.append(f'check pass flags in rerun: {sum(1 for p in passes if p)}/{len(passes)}')
# perf
rp = load(f'{ref}/perf.jsonl'); npf = load(f'{new}/perf.jsonl')
rep.append('perf (steps/s): reference median over 3 repeats vs rerun (1 repeat)')
for d in npf:
    refs = [x['steps_per_s'] for x in rp if x['n'] == d['n'] and x['kernel'] == d['kernel']]
    m = st.median(refs)
    rep.append(f"  N={d['n']:6d} {d['kernel']:5s} ref {m:10.1f} [{min(refs):.1f}-{max(refs):.1f}]  rerun {d['steps_per_s']:10.1f}  ratio {d['steps_per_s']/m:.4f}")
open(f'{out}/repro_report.txt', 'w').write('\n'.join(rep) + '\n')
print('\n'.join(rep))
EOF
cp $R/check_log.txt $R/sweep_log.txt $R/perf_log.txt "$OUT"/
cp $R/snapshots_sha256.txt "$OUT"/rerun_snapshots_sha256.txt
