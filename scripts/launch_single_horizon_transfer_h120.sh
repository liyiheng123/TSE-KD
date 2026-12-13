#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${SOLAR_KD_PYTHON:-python}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$PROJECT_ROOT"
mkdir -p paper_experiments/single_horizon_transfer_h120/logs
ARGS=(--stage launch)
if [ -n "${SOLAR_KD_GPUS:-}" ]; then ARGS+=(--gpus "$SOLAR_KD_GPUS"); fi
CUDA_VISIBLE_DEVICES="" nohup setsid "$PYTHON_BIN" -B -u paper_experiments/single_horizon_transfer_h120/run.py "${ARGS[@]}" \
    >> paper_experiments/single_horizon_transfer_h120/logs/pipeline.log 2>&1 < /dev/null &
printf '%s\n' "$!" > paper_experiments/single_horizon_transfer_h120/pipeline.pid
printf 'PID=%s max_GPUs=2 log=paper_experiments/single_horizon_transfer_h120/logs/pipeline.log\n' "$!"
