#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${SOLAR_KD_PYTHON:-python}"
CONFIG="configs/folsom_reverse_spatial_head_no_raad_x10_h60.yaml"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$PROJECT_ROOT"
"$PYTHON_BIN" -B -u scripts/train_pointwise_kd.py --config "$CONFIG" --stage train --gpu 4
"$PYTHON_BIN" -B -u scripts/train_pointwise_kd.py --config "$CONFIG" --stage evaluate --gpu 4
