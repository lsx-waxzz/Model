#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "${script_dir}/../.."
export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
exec "${PYTHON:-python}" -u scripts/search_hilbert_direct.py \
  --trials "${SEARCH_TRIALS:-12}" \
  --epochs "${TRAIN_EPOCHS:-50}" \
  --patience "${PATIENCE:-10}" \
  --gpu "${GPU:-0}" \
  --output "${OUTPUT_DIR:-search_results/HilbertSVDDirect_all}" \
  "$@"
