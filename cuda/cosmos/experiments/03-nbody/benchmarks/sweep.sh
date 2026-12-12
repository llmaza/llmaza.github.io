#!/usr/bin/env bash
set -euo pipefail
mkdir -p results
OUT="results/naive_benchmark.csv"
rm -f "$OUT"
for n in 256 1024 4096 16384 32768; do
  echo "===== N=$n ====="
  ./build/nbody --mode bench --n "$n" --warmup 3 --iters 20 --out "$OUT"
done
echo "Saved $OUT"
echo "N=100000 is intentionally opt-in (about 10 billion interactions per force step)."
