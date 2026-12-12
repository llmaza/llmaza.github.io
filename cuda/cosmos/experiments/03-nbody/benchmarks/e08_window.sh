#!/usr/bin/env bash
# Stage E08 follow-up (not pre-registered): does the length of the timed window explain the 2-3% gap between the
# unmodified sample's -benchmark time and the harness's fused NVIDIA step at large N (H0b)?
# Same N, same block size, timed windows of 10 and 100 steps, both programs alternated 3 times after a soak.
# Usage: bash benchmarks/e08_window.sh OUTDIR
set -euo pipefail
export PATH=$PATH:/usr/local/cuda/bin
OUT=$1; EXT=${EXT:-$HOME/e08ext}; BIN=${BIN:-./build/e08_compare}
export LD_LIBRARY_PATH=$EXT/sysroot/usr/lib/x86_64-linux-gnu
F=$OUT/window_test.txt; : > $F
$BIN --mode soak --sec 10
for rep in 1 2 3; do
  for it in 10 100; do
    echo "## rep=$rep program=sample n=100000 iterations=$it" >> $F
    $EXT/build_orig/nbody -benchmark -numbodies=100000 -i=$it -blockSize=256 2>&1 | grep "bodies," >> $F
    echo "## rep=$rep program=harness n=100000 steps=$it" >> $F
    $BIN --mode step --n 100000 --steppers nvfused:256 --rounds 1 --steps $it --out $OUT/window_step.jsonl 2>&1 | grep "\[step\]" >> $F
  done
done
cat $F
