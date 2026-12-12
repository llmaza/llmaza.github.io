#!/usr/bin/env bash
# Stage E08: copy the full E07 simulation snapshots and the profiler reports from the pod to durable local storage
# outside the git tree, and verify every file against the hashes recorded on the pod.
# Usage (on the local machine): bash benchmarks/e08_archive.sh ARCHIVE_DIR REPORT_FILE   [POD=rspod]
set -euo pipefail
A=$1; REP=$2; POD=${POD:-rspod}; SRC=/workspace/cosmos-exp03/results
mkdir -p "$A"
# 1. snapshots (tar stream, nothing else written to stdout on the pod side)
ssh "$POD" "cd $SRC/e07 && tar cf - snapshots snapshots_sha256.txt" | tar xf - -C "$A"
# 2. Nsight Systems reports of every stage (git-ignored in the repository because of size)
ssh "$POD" "cd $SRC && find . -name '*.nsys-rep' -print0 | tar cf - --null -T -" | tar xf - -C "$A"
# 3. verify
{
  echo "archive: $(basename "$A")/ (local directory outside the repository; copied from $POD:$SRC on $(date -u +%Y-%m-%dT%H:%M:%SZ))"
  (cd "$A/snapshots" && shasum -a 256 -c ../snapshots_sha256.txt | awk '{c[$NF]++} END {for (k in c) print "snapshots sha256 " k ": " c[k]}')
  n=$(ls "$A/snapshots" | wc -l | tr -d ' '); echo "snapshot files: $n"
  echo "nsys reports:"; (cd "$A" && find . -name '*.nsys-rep' -exec shasum -a 256 {} \;)
  ssh "$POD" "cd $SRC && find . -name '*.nsys-rep' -exec sha256sum {} \;" | sed 's/^/pod: /'
  du -sh "$A" | awk '{print "size: " $1}'
} > "$REP"
cat "$REP"
