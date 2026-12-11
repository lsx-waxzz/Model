#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "${script_dir}/../.."
export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg
exec "${PYTHON:-python}" -u scripts/run_hilbert_fixed_gate.py \
  --parallel "${PARALLEL:-3}" \
  --gpu "${GPU:-0}" \
  --epochs "${TRAIN_EPOCHS:-50}" \
  --patience "${PATIENCE:-10}" \
  --threads "${TORCH_THREADS:-2}" \
  --plot-count "${PLOT_COUNT:-8}" \
  "$@"
