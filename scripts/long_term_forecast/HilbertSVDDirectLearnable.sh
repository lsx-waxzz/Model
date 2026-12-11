#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "${script_dir}/../.."
export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg
python_bin="${PYTHON:-.venv-hilbert-linux/bin/python}"
exec "$python_bin" -u scripts/run_hilbert_learnable.py \
  --phase-energy "${PHASE_ENERGY:-0.7}" \
  --parallel "${PARALLEL:-6}" \
  --gpu "${GPU:-0}" \
  --epochs "${TRAIN_EPOCHS:-50}" \
  --patience "${PATIENCE:-20}" \
  --threads "${TORCH_THREADS:-2}" \
  --plot-count "${PLOT_COUNT:-8}" \
  "$@"
