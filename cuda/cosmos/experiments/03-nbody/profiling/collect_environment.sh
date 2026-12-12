#!/usr/bin/env bash
set -euo pipefail
mkdir -p results
{
  date -Is
  echo '=== GPU ==='
  nvidia-smi || true
  echo '=== GPU model and compute capability ==='
  nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv,noheader || true
  echo '=== CUDA compiler ==='
  nvcc --version || true
  echo '=== Profilers ==='
  command -v nsys || true
  command -v ncu || true
  echo '=== source revision ==='
  git rev-parse HEAD 2>/dev/null || true
  echo '=== OS ==='
  uname -a
} | tee results/environment.txt
